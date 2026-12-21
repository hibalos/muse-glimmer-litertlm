#!/usr/bin/env python3
"""Phase 1 comprehensive tiny-model verification for MuseGlimmerExtension.

Covers all 8 items in the spec plus additional safety checks:
  1. Patch numerical parity (HF eager vs patched, forward + attr restoration, norm edge inputs)
  2. Prefill/decode torch.export
  3. v2 streaming weight name resolution (zero renames)
  4. v2 export to .tflite (GPU composite OFF, GPU composite ON, INT4 b32 + .litertlm bundle)
     + ALL-TENSOR rank <= 4 inspection across every subgraph (not just I/O)
     + GQA=16 / head_dim=128 variant check
  5. Raw TFLite fp32 vs HF eager fp32 numerical parity (padding-safe N-1 prefill + decode + 8 decode steps + split prefill)
  6. NoPE sensitivity control test (verify turning RoPE on for full layer causes divergence)
  7. Externalized embedder parity (verify embed_norm is included)
  8. Sliding-window boundary parity (lengths 15, 16, 17, 31, 32, 33 across window=16)
"""

from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
from ai_edge_litert import interpreter as litert_interpreter
from litert_torch.generative.export_hf import export as export_mod
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.model_ext import testing

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
import muse_glimmer_extension as ext_mod  # noqa: E402


def build_tiny_config(
    meta_dir: str,
    *,
    hidden_size: int = 256,
    intermediate_size: int = 512,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int = 64,
    num_hidden_layers: int = 4,
    sliding_window: int = 16,
    vocab_size: int = 512,
    nope_on_full: bool = True,
):
  cfg = transformers.AutoConfig.from_pretrained(meta_dir)
  tc = cfg.text_config
  tc.hidden_size = hidden_size
  tc.intermediate_size = intermediate_size
  tc.num_attention_heads = num_attention_heads
  tc.num_key_value_heads = num_key_value_heads
  tc.head_dim = head_dim
  tc.num_hidden_layers = num_hidden_layers
  tc.layer_types = ["sliding_attention"] * (num_hidden_layers - 1) + [
      "full_attention"
  ]
  tc.layer_rope_theta = [500000.0] * (num_hidden_layers - 1) + (
      [0] if nope_on_full else [500000.0]
  )
  tc.sliding_window = sliding_window
  tc.vocab_size = vocab_size
  tc.bos_token_id = 1
  tc.eos_token_id = 2
  tc.pad_token_id = 0
  tc.max_position_embeddings = 256
  # Keep exact production scaling/softcap/eps parameters:
  # qk_scale_factor=3.87, output_multiplier=0.19611613513818404,
  # final_logit_softcapping=20.0, rms_norm_eps=1e-5, post_norm_eps=1e-8

  if hasattr(cfg, "vision_config") and cfg.vision_config is not None:
    vc = cfg.vision_config
    for attr, val in [
        ("hidden_size", 64),
        ("intermediate_size", 128),
        ("num_hidden_layers", 2),
        ("num_attention_heads", 4),
        ("head_dim", 16),
        ("image_size", 32),
        ("patch_size", 16),
        ("out_hidden_size", hidden_size),
    ]:
      if hasattr(vc, attr):
        setattr(vc, attr, val)
    if getattr(vc, "layer_types", None) is not None:
      vc.layer_types = list(vc.layer_types)[:2]
    if getattr(vc, "layer_rope_theta", None) is not None:
      vc.layer_rope_theta = list(vc.layer_rope_theta)[:2]

  for attr, val in [
      ("vocab_size", vocab_size),
      ("bos_token_id", 1),
      ("eos_token_id", 2),
      ("pad_token_id", 0),
  ]:
    if hasattr(cfg, attr):
      setattr(cfg, attr, val)
  return cfg


def build_tiny_model(cfg, seed: int = 42):
  torch.manual_seed(seed)
  model = transformers.MuseGlimmerForConditionalGeneration(cfg)
  model = model.to(torch.float32).eval()
  # Re-initialize ALL parameters randomly (including 0-initialized centered RMSNorm weights!)
  with torch.no_grad():
    for name, p in model.named_parameters():
      if "norm" in name:
        p.normal_(0.0, 0.1)
      else:
        p.normal_(0.0, 0.02)
  return model


def check_all_subgraph_tensor_ranks(
    tflite_path: str, max_rank: int = 4
) -> dict[str, Any]:
  interp = litert_interpreter.Interpreter(model_path=tflite_path)
  interp.allocate_tensors()
  violations = []
  total_tensors = 0
  num_subgraphs = getattr(interp, "num_subgraphs", lambda: 1)()
  for sg_idx in range(num_subgraphs):
    details = interp.get_tensor_details(subgraph_index=sg_idx)
    total_tensors += len(details)
    for d in details:
      shape = tuple(int(x) for x in d["shape"])
      rank = len(shape)
      if rank > max_rank:
        violations.append({
            "subgraph": sg_idx,
            "name": d.get("name"),
            "shape": list(shape),
            "rank": rank,
        })
  return {
      "path": os.path.basename(tflite_path),
      "num_subgraphs": num_subgraphs,
      "total_tensors": total_tensors,
      "max_rank_allowed": max_rank,
      "violations": violations,
      "passed": len(violations) == 0,
  }


def find_tflite_files(out_dir: str) -> dict[str, str]:
  found: dict[str, str] = {}
  for root, _, files in os.walk(out_dir):
    for f in files:
      full = os.path.join(root, f)
      if f.endswith(".tflite"):
        if "embed" in f.lower():
          found["embedder"] = full
        else:
          found.setdefault("model", full)
      elif f.endswith(".litertlm"):
        found["litertlm"] = full
  return found


class RawTFLiteRunner:
  """Minimal padding-safe raw TFLite runner (embedder.tflite + model.tflite)."""

  def __init__(self, model_path: str, embedder_path: str):
    self.model_interp = litert_interpreter.Interpreter(model_path=model_path)
    self.emb_interp = litert_interpreter.Interpreter(model_path=embedder_path)
    self.model_sigs = self.model_interp.get_signature_list()
    self.emb_sigs = self.emb_interp.get_signature_list()
    print(f"  model signatures: {list(self.model_sigs.keys())}", flush=True)
    print(f"  embedder signatures: {list(self.emb_sigs.keys())}", flush=True)
    d_sig = next(k for k in self.model_sigs if k.startswith("decode"))
    d_in = self.model_interp.get_signature_runner(d_sig).get_input_details()
    non_kv = {k: (list(v["shape"]), str(v["dtype"])) for k, v in d_in.items() if not k.startswith("kv_cache_")}
    print(f"  decode non-kv inputs: {non_kv}", flush=True)

  def _pick_emb_sig(self) -> str:
    for k in self.emb_sigs:
      if "embed" in k:
        return k
    return next(iter(self.emb_sigs.keys()))

  def embed(self, token_ids: np.ndarray) -> np.ndarray:
    """Embed token_ids of shape [1, L] -> [1, L, H] (handles single-token or batched embedder)."""
    sig_name = self._pick_emb_sig()
    runner = self.emb_interp.get_signature_runner(sig_name)
    in_details = runner.get_input_details()
    in_key = next(iter(in_details.keys()))
    in_shape = tuple(in_details[in_key]["shape"])
    in_dtype = in_details[in_key]["dtype"]

    if token_ids.ndim == 1:
      token_ids = token_ids[None, :]
    seq_len = token_ids.shape[1]

    if len(in_shape) == 2 and in_shape[1] == 1:
      outs = []
      for i in range(seq_len):
        tok = token_ids[:, i : i + 1].astype(in_dtype)
        res = runner(**{in_key: tok})
        outs.append(next(iter(res.values())))
      return np.concatenate(outs, axis=1)
    elif len(in_shape) == 1 and in_shape[0] == 1:
      outs = []
      for i in range(seq_len):
        tok = token_ids[0, i : i + 1].astype(in_dtype)
        res = runner(**{in_key: tok})
        val = next(iter(res.values()))
        if val.ndim == 2:
          val = val[None, :, :]
        outs.append(val)
      return np.concatenate(outs, axis=1)
    else:
      # Fixed-length or dynamic embedder
      target_len = in_shape[-1]
      if target_len > 0 and seq_len != target_len:
        outs = []
        for start in range(0, seq_len, target_len):
          chunk = token_ids[:, start : start + target_len]
          orig = chunk.shape[1]
          if orig < target_len:
            pad = np.zeros((1, target_len - orig), dtype=token_ids.dtype)
            chunk = np.concatenate([chunk, pad], axis=1)
          res = runner(**{in_key: chunk.astype(in_dtype)})
          outs.append(next(iter(res.values()))[:, :orig, :])
        return np.concatenate(outs, axis=1)
      res = runner(**{in_key: token_ids.astype(in_dtype)})
      return next(iter(res.values()))

  def _init_kv_cache(self, sig_name: str) -> dict[str, np.ndarray]:
    runner = self.model_interp.get_signature_runner(sig_name)
    cache = {}
    for k, d in runner.get_input_details().items():
      if k.startswith("kv_cache_"):
        cache[k] = np.zeros(d["shape"], dtype=d["dtype"])
    return cache

  def _make_mask(
      self,
      sig_details: dict[str, Any],
      q_positions: np.ndarray,
      valid_q: int,
      cache_len: int,
      sliding_window: int | None,
  ) -> dict[str, np.ndarray]:
    out = {}
    q_len = len(q_positions)
    kv_pos = np.arange(cache_len)[None, :]  # [1, C]
    q_pos = q_positions[:, None]  # [Q, 1]
    for k, d in sig_details.items():
      if "mask" not in k:
        continue
      is_local = "local" in k or "sliding" in k
      allow = kv_pos <= q_pos
      if is_local and sliding_window is not None:
        allow = allow & (kv_pos > (q_pos - sliding_window))
      # For padded query positions, allow attending to position 0 to avoid NaN softmax
      for qi in range(valid_q, q_len):
        allow[qi, :] = False
        allow[qi, 0] = True
      shape = tuple(d["shape"])
      dtype = d["dtype"]
      if dtype == np.bool_:
        m = allow
      else:
        m = np.where(allow, 0.0, -1e9).astype(dtype)
      if len(shape) == 4:
        m = m[None, None, :, :]
      elif len(shape) == 3:
        m = m[None, :, :]
      out[k] = m.astype(dtype)
    return out

  def run_prefill_and_decode(
      self,
      token_ids: list[int],
      decode_steps: int,
      *,
      sliding_window: int = 16,
      prefill_chunk_size: int | None = None,
  ) -> tuple[np.ndarray, list[np.ndarray]]:
    """Padding-safe prefill (first N-1 tokens) + decode at pos N-1 + extra decode steps.

    Returns:
      first_logits: logits after seeing all N prompt tokens (shape [V])
      step_logits: list of logits for `decode_steps` greedy decode steps (each shape [V])
    """
    decode_sig = next(k for k in self.model_sigs if k.startswith("decode"))
    prefill_sigs = [k for k in self.model_sigs if k.startswith("prefill")]
    # Pick matching prefill sig
    prefill_sig = None
    if prefill_chunk_size is not None:
      for k in prefill_sigs:
        runner = self.model_interp.get_signature_runner(k)
        inp = runner.get_input_details()
        pos_key = next(x for x in inp if "pos" in x)
        if inp[pos_key]["shape"][-1] == prefill_chunk_size:
          prefill_sig = k
          break
      assert prefill_sig is not None, (
          f"Requested prefill_chunk_size={prefill_chunk_size} not found in {prefill_sigs}"
      )
    else:
      prefill_sig = prefill_sigs[0]

    decode_runner = self.model_interp.get_signature_runner(decode_sig)
    prefill_runner = self.model_interp.get_signature_runner(prefill_sig)
    p_in = prefill_runner.get_input_details()
    d_in = decode_runner.get_input_details()

    p_pos_key = next(x for x in p_in if "pos" in x)
    p_emb_key = next(x for x in p_in if "embed" in x or "token" in x)
    d_pos_key = next(x for x in d_in if "pos" in x)
    d_emb_key = next(x for x in d_in if "embed" in x or "token" in x)

    p_len = int(p_in[p_pos_key]["shape"][-1])
    kv_sample = next(v for k, v in p_in.items() if k.startswith("kv_cache_k_"))
    # k_ts_idx=2 -> shape is [batch, n_kv, cache_len, head_dim]
    cache_len = int(kv_sample["shape"][2])

    cache = self._init_kv_cache(prefill_sig)
    all_emb = self.embed(np.array([token_ids], dtype=np.int32))  # [1, N, H]
    n_prompt = len(token_ids)

    # 1. Prefill first N-1 tokens in chunks of p_len
    prefix_len = n_prompt - 1
    pos = 0
    while pos < prefix_len:
      chunk_end = min(pos + p_len, prefix_len)
      valid = chunk_end - pos
      emb_chunk = np.zeros(p_in[p_emb_key]["shape"], dtype=p_in[p_emb_key]["dtype"])
      emb_chunk[:, :valid, :] = all_emb[:, pos:chunk_end, :]
      pos_arr = np.zeros(p_in[p_pos_key]["shape"], dtype=p_in[p_pos_key]["dtype"])
      flat_pos = np.arange(pos, pos + p_len, dtype=np.int64)
      # Clamp padded positions to cache_len - 1 so scatter doesn't overwrite real KV slots
      if valid < p_len:
        flat_pos[valid:] = cache_len - 1
      pos_arr[...] = flat_pos.reshape(pos_arr.shape)

      kwargs = dict(cache)
      kwargs[p_emb_key] = emb_chunk
      kwargs[p_pos_key] = pos_arr
      kwargs.update(
          self._make_mask(p_in, flat_pos, valid, cache_len, sliding_window)
      )
      if "param_tensor" in p_in:
        pt = np.zeros(p_in["param_tensor"]["shape"], dtype=p_in["param_tensor"]["dtype"])
        pt[..., 0] = pos
        pt[..., 1] = pos + valid
        pt[..., 3] = valid
        kwargs["param_tensor"] = pt
      out = prefill_runner(**kwargs)
      for k in cache:
        if k in out:
          cache[k] = out[k]
      pos = chunk_end

    # 2. Decode last prompt token at position N-1 -> exact final-position logits
    def step_decode(tok_emb: np.ndarray, step_pos: int) -> np.ndarray:
      pos_arr = np.array([step_pos], dtype=d_in[d_pos_key]["dtype"]).reshape(
          d_in[d_pos_key]["shape"]
      )
      kwargs = dict(cache)
      kwargs[d_emb_key] = tok_emb.astype(d_in[d_emb_key]["dtype"]).reshape(
          d_in[d_emb_key]["shape"]
      )
      kwargs[d_pos_key] = pos_arr
      kwargs.update(
          self._make_mask(
              d_in, np.array([step_pos], dtype=np.int64), 1, cache_len, sliding_window
          )
      )
      if "param_tensor" in d_in:
        pt = np.zeros(d_in["param_tensor"]["shape"], dtype=d_in["param_tensor"]["dtype"])
        pt[..., 0] = step_pos
        pt[..., 1] = step_pos + 1
        pt[..., 3] = 1
        kwargs["param_tensor"] = pt
      out = decode_runner(**kwargs)
      for k in cache:
        if k in out:
          cache[k] = out[k]
      logits_key = next(k for k in out if "logit" in k)
      return np.asarray(out[logits_key]).reshape(-1)

    first_logits = step_decode(all_emb[:, n_prompt - 1 : n_prompt, :], n_prompt - 1)

    # 3. Greedy decode `decode_steps` additional steps
    step_logits = []
    cur_logits = first_logits
    cur_pos = n_prompt
    for _ in range(decode_steps):
      next_tok = int(np.argmax(cur_logits))
      next_emb = self.embed(np.array([[next_tok]], dtype=np.int32))
      cur_logits = step_decode(next_emb, cur_pos)
      step_logits.append(cur_logits)
      cur_pos += 1

    return first_logits, step_logits


def hf_eager_reference(
    model: torch.nn.Module,
    token_ids: list[int],
    decode_steps: int,
) -> tuple[np.ndarray, list[np.ndarray]]:
  if hasattr(model, "set_attn_implementation"):
    model.set_attn_implementation("eager")
  with torch.no_grad():
    ids = torch.tensor([token_ids], dtype=torch.long)
    out = model(input_ids=ids, use_cache=True)
    first_logits = out.logits[0, -1].cpu().float().numpy()
    past = out.past_key_values
    step_logits = []
    cur = first_logits
    for _ in range(decode_steps):
      nxt = int(np.argmax(cur))
      out = model(
          input_ids=torch.tensor([[nxt]], dtype=torch.long),
          past_key_values=past,
          use_cache=True,
      )
      cur = out.logits[0, -1].cpu().float().numpy()
      step_logits.append(cur)
      past = out.past_key_values
  return first_logits, step_logits


def test_norm_edge_cases(ext, model) -> dict[str, Any]:
  from transformers.models.muse_glimmer import modeling_muse_glimmer as m

  centered = model.model.language_model.layers[0].post_attention_layernorm
  final_norm = model.model.language_model.norm
  qk_norm = model.model.language_model.layers[0].self_attn.qk_norm
  embed_norm = model.model.language_model.embed_tokens.embed_norm

  cases = {
      "zeros": torch.zeros(1, 4, centered.weight.shape[0]),
      "tiny_1e-6": torch.full((1, 4, centered.weight.shape[0]), 1e-6),
      "low_var": torch.ones(1, 4, centered.weight.shape[0]) * 1e-4 + torch.randn(1, 4, centered.weight.shape[0]) * 1e-7,
      "large_amp": torch.randn(1, 4, centered.weight.shape[0]) * 1e3,
  }
  results = {}
  for cname, x in cases.items():
    with torch.no_grad():
      ref_c = centered(x)
      ref_f = final_norm(x)
      ref_q = qk_norm(x)
      ref_e = embed_norm(x)
    with ext.patch_model(model, None):
      with torch.no_grad():
        pat_c = centered(x)
        pat_f = final_norm(x)
        pat_q = qk_norm(x)
        pat_e = embed_norm(x)
    results[cname] = {
        "centered_max_diff": float((ref_c - pat_c).abs().max()),
        "final_max_diff": float((ref_f - pat_f).abs().max()),
        "qk_norm_max_diff": float((ref_q - pat_q).abs().max()),
        "embed_norm_max_diff": float((ref_e - pat_e).abs().max()),
    }
    assert all(
        v < 1e-4 for v in results[cname].values()
    ), f"Norm edge case failed for {cname}: {results[cname]}"
  return results


def main() -> None:
  meta_dir = sys.argv[1] if len(sys.argv) > 1 else "/content/muse_meta"
  work_dir = sys.argv[2] if len(sys.argv) > 2 else "/content/work/phase1"
  import shutil
  os.makedirs(work_dir, exist_ok=True)
  for sub in [
      "tiny_fp32_comp_off",
      "tiny_fp32_comp_on",
      "tiny_gqa16_comp_on",
      "tiny_int4_comp_on",
      "tiny_int4_comp_off",
  ]:
    shutil.rmtree(os.path.join(work_dir, sub), ignore_errors=True)

  ext = ext_mod.MuseGlimmerExtension()
  report: dict[str, Any] = {"tests": {}}

  print("=== Building tiny model (4 layers: 3 sliding + 1 NoPE full, window=16) ===", flush=True)
  cfg = build_tiny_config(meta_dir, nope_on_full=True)
  model = build_tiny_model(cfg, seed=42)

  # Verify is_sliding / layer_type restoration
  attn0 = model.model.language_model.layers[0].self_attn
  attn3 = model.model.language_model.layers[3].self_attn
  had_is_sliding_before = hasattr(attn0, "is_sliding")
  with ext.patch_model(model, None):
    assert getattr(attn0, "is_sliding") is True
    assert getattr(attn0, "layer_type") == "sliding_attention"
    assert getattr(attn3, "is_sliding") is False
    assert getattr(attn3, "layer_type") == "full_attention"
  assert hasattr(attn0, "is_sliding") == had_is_sliding_before
  print("[PASS] is_sliding / layer_type bridged and cleanly restored.", flush=True)

  # 1. Patch numerical parity + norm edge cases
  print("\n=== Test 1: Patch numerical parity + norm edge cases ===", flush=True)
  sample_ids = torch.tensor([[1, 10, 20, 30, 40, 50, 60, 70]], dtype=torch.long)
  testing.assert_patch_numerical_parity(
      ext, model, sample_kwargs={"input_ids": sample_ids}, atol=1e-4, rtol=1e-4
  )
  norm_edges = test_norm_edge_cases(ext, model)
  report["tests"]["1_patch_parity"] = {"passed": True, "norm_edge_cases": norm_edges}
  print("[PASS] Test 1 passed.", flush=True)

  # 2. Prefill/decode torch.export
  print("\n=== Test 2: Prefill/decode torch.export ===", flush=True)
  exp_cfg = exportable_module_config.ExportableModuleConfig(
      model=meta_dir,
      externalize_embedder=True,
      export_vision_encoder=False,
  )
  testing.assert_tiny_prefill_decode_torch_export(ext, model, export_config=exp_cfg)
  report["tests"]["2_torch_export"] = {"passed": True}
  print("[PASS] Test 2 passed.", flush=True)

  # 3. v2 weights resolvable
  print("\n=== Test 3: v2 weights resolvable ===", flush=True)
  resolved = testing.assert_v2_weights_resolvable(ext, model, export_config=exp_cfg)
  report["tests"]["3_v2_weights_resolvable"] = {
      "passed": True,
      "num_resolved": len(resolved),
  }
  print(f"[PASS] Test 3 passed ({len(resolved)} weights resolved).", flush=True)

  # 4a. v2 export (fp32, GPU composites OFF, cache=64)
  print("\n=== Test 4a: Tiny v2 export (fp32, GPU composites OFF, cache=64) ===", flush=True)
  dir_fp32_off = os.path.join(work_dir, "tiny_fp32_comp_off")
  testing.assert_tiny_v2_export(
      ext,
      model,
      target="cpu_gpu",
      prefill_lengths=(8, 16),
      cache_length=64,
      output_dir=dir_fp32_off,
      max_tensor_rank=4,
      export_kwargs={
          "quantization_recipe": "none",
          "apply_gpu_composites": False,
          "use_sdpa_composite": False,
          "use_rope_composite": False,
          "use_qkv_norm_rope_composite": False,
          "enable_gpu_dynamic_cache": False,
          "externalize_embedder": True,
          "export_vision_encoder": False,
          "keep_temporary_files": True,
          "bundle_litert_lm": False,
      },
  )
  files_off = find_tflite_files(dir_fp32_off)
  rank_off_model = check_all_subgraph_tensor_ranks(files_off["model"], max_rank=4)
  rank_off_emb = check_all_subgraph_tensor_ranks(files_off["embedder"], max_rank=4)
  assert rank_off_model["passed"] and rank_off_emb["passed"], (
      f"Rank>4 violation (OFF): {rank_off_model} {rank_off_emb}"
  )
  report["tests"]["4a_v2_export_fp32_comp_off"] = {
      "passed": True,
      "model_rank_check": rank_off_model,
      "embedder_rank_check": rank_off_emb,
  }
  print(
      f"[PASS] Test 4a passed (model tensors={rank_off_model['total_tensors']}, "
      f"embedder tensors={rank_off_emb['total_tensors']}, max_rank<=4).",
      flush=True,
  )

  # 4b. v2 export (fp32, GPU composites ON, cache=64)
  print("\n=== Test 4b: Tiny v2 export (fp32, GPU composites ON, cache=64) ===", flush=True)
  dir_fp32_on = os.path.join(work_dir, "tiny_fp32_comp_on")
  testing.assert_tiny_v2_export(
      ext,
      model,
      target="cpu_gpu",
      prefill_lengths=(8, 16),
      cache_length=64,
      output_dir=dir_fp32_on,
      max_tensor_rank=4,
      export_kwargs={
          "quantization_recipe": "none",
          "apply_gpu_composites": True,
          "externalize_embedder": True,
          "export_vision_encoder": False,
          "keep_temporary_files": True,
          "bundle_litert_lm": False,
      },
  )
  files_on = find_tflite_files(dir_fp32_on)
  rank_on_model = check_all_subgraph_tensor_ranks(files_on["model"], max_rank=4)
  rank_on_emb = check_all_subgraph_tensor_ranks(files_on["embedder"], max_rank=4)
  assert rank_on_model["passed"] and rank_on_emb["passed"], (
      f"Rank>4 violation (ON): {rank_on_model} {rank_on_emb}"
  )
  report["tests"]["4b_v2_export_fp32_comp_on"] = {
      "passed": True,
      "model_rank_check": rank_on_model,
      "embedder_rank_check": rank_on_emb,
  }
  print(
      f"[PASS] Test 4b passed (model tensors={rank_on_model['total_tensors']}, "
      f"embedder tensors={rank_on_emb['total_tensors']}, max_rank<=4).",
      flush=True,
  )

  # 5. Raw TFLite fp32 vs HF eager numerical parity (prefill + 8 decode + split prefill)
  print("\n=== Test 5: Raw TFLite fp32 vs HF eager parity ===", flush=True)
  runner = RawTFLiteRunner(files_off["model"], files_off["embedder"])
  prompt_ids = [1, 15, 42, 77, 108, 203, 19, 311, 88, 5, 199, 250]
  hf_first, hf_steps = hf_eager_reference(model, prompt_ids, decode_steps=8)
  rt_first, rt_steps = runner.run_prefill_and_decode(
      prompt_ids, decode_steps=8, sliding_window=16, prefill_chunk_size=16
  )
  rt_split_first, _ = runner.run_prefill_and_decode(
      prompt_ids, decode_steps=0, sliding_window=16, prefill_chunk_size=8
  )
  diff_first = float(np.max(np.abs(hf_first - rt_first)))
  diff_steps = [float(np.max(np.abs(a - b))) for a, b in zip(hf_steps, rt_steps)]
  diff_split = float(np.max(np.abs(hf_first - rt_split_first)))
  print(
      f"  first_logits max_abs_diff={diff_first:.6e}, "
      f"decode_8 max={max(diff_steps):.6e}, split_prefill diff={diff_split:.6e}",
      flush=True,
  )
  assert diff_first <= 1e-3, f"First logits mismatch: {diff_first}"
  assert max(diff_steps) <= 1e-3, f"Decode steps mismatch: {diff_steps}"
  assert diff_split <= 1e-3, f"Split prefill mismatch: {diff_split}"
  report["tests"]["5_raw_tflite_parity"] = {
      "passed": True,
      "first_logits_max_abs_diff": diff_first,
      "decode_8_max_abs_diffs": diff_steps,
      "split_prefill_max_abs_diff": diff_split,
  }
  print("[PASS] Test 5 passed.", flush=True)

  # 6. NoPE sensitivity control test
  print("\n=== Test 6: NoPE sensitivity control test ===", flush=True)
  cfg_rope_all = build_tiny_config(meta_dir, nope_on_full=False)
  model_rope_all = transformers.MuseGlimmerForConditionalGeneration(cfg_rope_all).to(torch.float32).eval()
  model_rope_all.load_state_dict(model.state_dict(), strict=False)
  hf_rope_first, _ = hf_eager_reference(model_rope_all, prompt_ids, decode_steps=0)
  nope_diff = float(np.max(np.abs(rt_first - hf_rope_first)))
  print(
      f"  NoPE-off control max_abs_diff={nope_diff:.6e} "
      f"({nope_diff / max(diff_first, 1e-12):.1f}x vs parity diff)",
      flush=True,
  )
  assert nope_diff > 1e-3 and nope_diff > 1000 * diff_first, (
      f"NoPE sensitivity too small: {nope_diff} (parity={diff_first})"
  )
  report["tests"]["6_nope_sensitivity"] = {
      "passed": True,
      "nope_off_max_abs_diff": nope_diff,
  }
  print("[PASS] Test 6 passed.", flush=True)

  # 7. Externalized embedder includes embed_norm
  print("\n=== Test 7: Externalized embedder parity (embed_norm included) ===", flush=True)
  test_emb_ids = np.array([[1, 17, 63, 211, 499]], dtype=np.int32)
  with torch.no_grad():
    hf_emb = model.get_input_embeddings()(torch.tensor(test_emb_ids, dtype=torch.long)).cpu().numpy()
    raw_emb_no_norm = torch.nn.functional.embedding(
        torch.tensor(test_emb_ids, dtype=torch.long),
        model.get_input_embeddings().weight,
    ).cpu().numpy()
  rt_emb = runner.embed(test_emb_ids)
  emb_diff = float(np.max(np.abs(hf_emb - rt_emb)))
  no_norm_diff = float(np.max(np.abs(raw_emb_no_norm - rt_emb)))
  print(
      f"  embedder vs HF(with embed_norm) diff={emb_diff:.6e}; "
      f"vs raw(no norm) diff={no_norm_diff:.6e}",
      flush=True,
  )
  assert emb_diff <= 1e-4, f"Embedder parity failed: {emb_diff}"
  assert no_norm_diff > 0.1, f"Embedder appears missing embed_norm: {no_norm_diff}"
  report["tests"]["7_embedder_norm_parity"] = {
      "passed": True,
      "with_embed_norm_max_abs_diff": emb_diff,
      "without_embed_norm_max_abs_diff": no_norm_diff,
  }
  print("[PASS] Test 7 passed.", flush=True)

  # 8. Sliding-window boundary parity (lengths 15, 16, 17, 31, 32, 33 across window=16)
  print("\n=== Test 8: Sliding-window boundary parity (window=16) ===", flush=True)
  rng = np.random.default_rng(123)
  long_seq = [1] + rng.integers(5, 500, size=40).tolist()
  boundary_results = {}
  for length in [15, 16, 17, 31, 32, 33]:
    seq = long_seq[:length]
    hf_l, _ = hf_eager_reference(model, seq, decode_steps=0)
    rt_l, _ = runner.run_prefill_and_decode(
        seq, decode_steps=0, sliding_window=16, prefill_chunk_size=16
    )
    d = float(np.max(np.abs(hf_l - rt_l)))
    boundary_results[str(length)] = d
    print(f"  len={length}: max_abs_diff={d:.6e}", flush=True)
    assert d <= 1e-3, f"Sliding boundary mismatch at len={length}: {d}"
  report["tests"]["8_sliding_window_boundaries"] = {
      "passed": True,
      "max_abs_diff_by_len": boundary_results,
  }
  print("[PASS] Test 8 passed.", flush=True)

  # 9. GQA=16 / head_dim=128 variant check
  print("\n=== Extra Test 9: Production-ratio GQA=16 (16Q/1KV, head_dim=128) ===", flush=True)
  cfg_gqa16 = build_tiny_config(
      meta_dir,
      hidden_size=256,
      intermediate_size=512,
      num_attention_heads=16,
      num_key_value_heads=1,
      head_dim=128,
      num_hidden_layers=4,
      sliding_window=16,
      vocab_size=512,
  )
  model_gqa16 = build_tiny_model(cfg_gqa16, seed=99)
  dir_gqa16 = os.path.join(work_dir, "tiny_gqa16_comp_on")
  testing.assert_tiny_v2_export(
      ext,
      model_gqa16,
      target="cpu_gpu",
      prefill_lengths=(8, 16),
      cache_length=64,
      output_dir=dir_gqa16,
      max_tensor_rank=4,
      export_kwargs={
          "quantization_recipe": "none",
          "apply_gpu_composites": True,
          "externalize_embedder": True,
          "export_vision_encoder": False,
          "keep_temporary_files": True,
          "bundle_litert_lm": False,
      },
  )
  files_gqa16 = find_tflite_files(dir_gqa16)
  rank_gqa16 = check_all_subgraph_tensor_ranks(files_gqa16["model"], max_rank=4)
  assert rank_gqa16["passed"], f"GQA=16 rank violation: {rank_gqa16}"
  report["tests"]["9_gqa16_export"] = {"passed": True, "rank_check": rank_gqa16}
  print("[PASS] Extra Test 9 (GQA=16) passed.", flush=True)

  # 10. INT4 tiny .litertlm bundle (optional when invoked via orchestrator subprocesses)
  if os.environ.get("SKIP_BUNDLE") != "1":
    print("\n=== Extra Test 10: INT4 b32 tiny export + .litertlm bundles (comp ON & OFF) ===", flush=True)
    for label, comp_on in [("int4_comp_on", True), ("int4_comp_off", False)]:
      out_d = os.path.join(work_dir, f"tiny_{label}")
      ckpt_d = os.path.join(work_dir, "tiny_ckpt_real_vocab")
      if not os.path.exists(ckpt_d):
        os.makedirs(ckpt_d, exist_ok=True)
        cfg_tok = build_tiny_config(
            meta_dir,
            hidden_size=256,
            intermediate_size=512,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            num_hidden_layers=4,
            sliding_window=16,
            vocab_size=202048,
        )
        cfg_tok.text_config.bos_token_id = 200000
        cfg_tok.text_config.eos_token_id = 200001
        cfg_tok.text_config.pad_token_id = 200018
        cfg_tok.bos_token_id = 200000
        cfg_tok.eos_token_id = 200001
        cfg_tok.pad_token_id = 200018
        m_tok = build_tiny_model(cfg_tok, seed=7)
        m_tok.save_pretrained(ckpt_d)
        for fname in [
            "tokenizer.json",
            "tokenizer_config.json",
            "generation_config.json",
            "chat_template.jinja",
        ]:
          src_f = os.path.join(meta_dir, fname)
          if os.path.exists(src_f):
            with open(src_f, "rb") as sf, open(os.path.join(ckpt_d, fname), "wb") as df:
              df.write(sf.read())
        del m_tok

      export_mod.export(
          model=ckpt_d,
          output_dir=out_d,
          task="text_generation",
          target="cpu_gpu",
          model_extension=ext,
          use_v2=True,
          delete_in_memory_params=True,
          quantization_recipe="dynamic_wi4b32_afp32",
          apply_gpu_composites=comp_on,
          externalize_embedder=True,
          export_vision_encoder=False,
          prefill_lengths=[16],
          cache_length=64,
          bundle_litert_lm=True,
          keep_temporary_files=True,
          litert_lm_llm_metadata_override="none",
          use_jinja_template=False,
      )
      fmap = find_tflite_files(out_d)
      assert "litertlm" in fmap, f"No .litertlm produced in {out_d}: {os.listdir(out_d)}"
      rc_m = check_all_subgraph_tensor_ranks(fmap["model"], max_rank=4)
      assert rc_m["passed"], f"Rank>4 in {label}: {rc_m}"
      report["tests"][f"10_bundle_{label}"] = {
          "passed": True,
          "litertlm_path": fmap["litertlm"],
          "litertlm_size_mb": round(os.path.getsize(fmap["litertlm"]) / 1e6, 2),
          "rank_check": rc_m,
      }
      print(
          f"[PASS] {label}: {fmap['litertlm']} ({os.path.getsize(fmap['litertlm'])/1e6:.2f} MB)",
          flush=True,
      )

  out_json = os.path.join(work_dir, "phase1_results.json")
  with open(out_json, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
  print(f"\n=== ALL PHASE 1 TESTS PASSED ===\nSaved: {out_json}", flush=True)


if __name__ == "__main__":
  main()
