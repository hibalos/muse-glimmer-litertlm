"""litert-torch ModelExtension for meta-models/Muse-Glimmer-1.5-30B (text decoder).

Design principles:
- Preserve all parameter names unchanged so v2 streaming weight loading resolves directly
  from the Hugging Face safetensors checkpoint.
- Patch the three RMSNorm variants faithfully:
  1. MuseGlimmerTextCenteredRMSNorm: (1 + weight) scaling in fp32 (input/pre_ff eps=1e-5,
     post_attn/post_ff eps=1e-8).
  2. MuseGlimmerRMSNorm (with_scale=True): direct weight scaling in fp32 (final norm).
  3. MuseGlimmerRMSNorm (with_scale=False): weightless eager fp32 RMSNorm (embed_norm, qk_norm).
- Preserve HF attention forward (including qk_scale_factor=3.87 on Q only, NoPE layers where
  layer_rope_theta==0, full-width sigmoid gate_proj, and outer output_multiplier +
  final_logit_softcapping=20.0).
- Bridge Transformers' `is_local_attention` attribute to litert-torch's expected `is_sliding`
  and `layer_type` attributes on each attention module during export so GPU SDPA composites
  do not misclassify sliding-window layers as global attention.
- Force `externalize_embedder=True` and `export_vision_encoder=False` to avoid multimodal
  boolean index assignment in MuseGlimmerModel.forward when inputs_embeds is None.
"""

from __future__ import annotations

import contextlib
import dataclasses

import torch
import transformers
from litert_torch.generative.export_hf.model_ext import extension
from litert_torch.generative.layers import normalization


def _centered_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
  """HF parity: x * rsqrt(mean(x^2) + eps) * (1 + weight), computed in fp32."""
  dtype = hidden_states.dtype
  x = hidden_states.to(torch.float32)
  w = 1.0 + self.weight.to(torch.float32)
  y = normalization.rms_norm_with_hlfb(
      x,
      w,
      self.eps,
      torch.ones((w.shape[0],), dtype=torch.float32, device=x.device),
  )
  return y.to(dtype)


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
  """MuseGlimmerRMSNorm: weighted (final norm) vs weightless (embed_norm, qk_norm)."""
  dtype = hidden_states.dtype
  x = hidden_states.to(torch.float32)
  if self.with_scale:
    w = self.weight.to(torch.float32)
    y = normalization.rms_norm_with_hlfb(
        x,
        w,
        self.variance_epsilon,
        torch.ones((w.shape[0],), dtype=torch.float32, device=x.device),
    )
    return y.to(dtype)
  y = x * torch.pow(
      x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon, -0.5
  )
  return y.to(dtype)


@extension.register_model_extension()
class MuseGlimmerExtension(extension.ModelExtension):
  """ModelExtension for Muse Glimmer 1.5 text decoder export."""

  model_types = ("muse_glimmer", "muse_glimmer_text")
  is_causal_text_model = True

  def get_hf_model_cls(self, task, model_config, export_config):
    del task, export_config
    if getattr(model_config, "model_type", None) == "muse_glimmer":
      return transformers.AutoModelForImageTextToText
    return None

  def update_export_config(self, export_config, model_config):
    del model_config
    return dataclasses.replace(
        export_config,
        externalize_embedder=True,
        export_vision_encoder=False,
    )

  def get_export_defaults(self, config_dict, task=None, target="cpu_gpu"):
    del config_dict, task
    is_npu = str(target or "").startswith("npu")
    return extension.ExportDefaults(
        task=extension.ExportTask.TEXT_GENERATION,
        export_kwargs={
            "quantization_recipe": (
                "dynamic_wi8_afp32" if is_npu else "dynamic_wi4b32_afp32"
            ),
            "externalize_embedder": True,
            "export_vision_encoder": False,
            "litert_lm_llm_metadata_override": "none",
        },
    )

  @contextlib.contextmanager
  def patch_model(self, model, export_config):
    del export_config
    from transformers.models.muse_glimmer import modeling_muse_glimmer as m

    saved_forwards = []
    saved_attn_attrs = []
    try:
      saved_forwards.append((
          m.MuseGlimmerTextCenteredRMSNorm,
          m.MuseGlimmerTextCenteredRMSNorm.forward,
      ))
      m.MuseGlimmerTextCenteredRMSNorm.forward = _centered_rms_norm_forward

      saved_forwards.append((m.MuseGlimmerRMSNorm, m.MuseGlimmerRMSNorm.forward))
      m.MuseGlimmerRMSNorm.forward = _rms_norm_forward

      # Bridge Transformers' `is_local_attention` to litert-torch's `is_sliding` / `layer_type`
      # so GPU SDPA / runtime_bmm composites classify sliding vs global layers accurately.
      if model is not None:
        for module in model.modules():
          if isinstance(module, m.MuseGlimmerTextAttention):
            has_is_sliding = hasattr(module, "is_sliding")
            prev_is_sliding = getattr(module, "is_sliding", None)
            has_layer_type = hasattr(module, "layer_type")
            prev_layer_type = getattr(module, "layer_type", None)
            saved_attn_attrs.append((
                module,
                has_is_sliding,
                prev_is_sliding,
                has_layer_type,
                prev_layer_type,
            ))
            is_local = bool(getattr(module, "is_local_attention", False))
            module.is_sliding = is_local
            layer_types = getattr(
                getattr(module, "config", None), "layer_types", None
            )
            layer_idx = getattr(module, "layer_idx", None)
            if layer_types is not None and layer_idx is not None:
              module.layer_type = layer_types[layer_idx]
            else:
              module.layer_type = (
                  "sliding_attention" if is_local else "full_attention"
              )
      yield
    finally:
      for cls, fwd in reversed(saved_forwards):
        cls.forward = fwd
      for (
          module,
          has_is_sliding,
          prev_is_sliding,
          has_layer_type,
          prev_layer_type,
      ) in reversed(saved_attn_attrs):
        if has_is_sliding:
          module.is_sliding = prev_is_sliding
        elif hasattr(module, "is_sliding"):
          delattr(module, "is_sliding")
        if has_layer_type:
          module.layer_type = prev_layer_type
        elif hasattr(module, "layer_type"):
          delattr(module, "layer_type")
