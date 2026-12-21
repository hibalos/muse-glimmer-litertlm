#!/usr/bin/env python3
"""Full-vocabulary 24-prompt first-token logits evaluation for exported LiteRT TFLite models.

Uses padding-safe prefill (first N-1 tokens in chunks) + 1-token decode at position N-1
with exact sliding_window=2048, bool/float attention mask, and `param_tensor` (if present),
then compares directly against `hf_bf16_logits.npz` using `03_eval_metrics.py`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from ai_edge_litert import interpreter as litert_interpreter

sys.path.insert(0, str(Path(__file__).resolve().parent))
spec = importlib.util.spec_from_file_location(
    "eval_metrics", str(Path(__file__).resolve().parent / "03_eval_metrics.py")
)
em = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(em)


class RawTFLiteLogitsRunner:
  def __init__(self, model_path: str, embedder_path: str, num_threads: int = 16):
    self.model_interp = litert_interpreter.Interpreter(
        model_path=model_path, num_threads=num_threads
    )
    self.emb_interp = litert_interpreter.Interpreter(
        model_path=embedder_path, num_threads=num_threads
    )
    self.model_sigs = self.model_interp.get_signature_list()
    self.emb_sigs = self.emb_interp.get_signature_list()
    print(f"model signatures: {list(self.model_sigs.keys())}", flush=True)
    print(f"embedder signatures: {list(self.emb_sigs.keys())}", flush=True)

  def _pick_emb_sig(self) -> str:
    for k in self.emb_sigs:
      if "embed" in k:
        return k
    return next(iter(self.emb_sigs.keys()))

  def embed(self, token_ids: np.ndarray) -> np.ndarray:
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

  @staticmethod
  def _make_mask(
      sig_details: dict[str, Any],
      q_positions: np.ndarray,
      valid_q: int,
      cache_len: int,
      sliding_window: int,
  ) -> dict[str, np.ndarray]:
    out = {}
    q_len = len(q_positions)
    kv_pos = np.arange(cache_len)[None, :]
    q_pos = q_positions[:, None]
    for k, d in sig_details.items():
      if "mask" not in k:
        continue
      is_local = "local" in k or "sliding" in k
      allow = kv_pos <= q_pos
      if is_local:
        allow = allow & (kv_pos > (q_pos - sliding_window))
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

  def first_token_logits(
      self,
      token_ids: list[int],
      *,
      sliding_window: int = 2048,
      prefill_chunk_size: int = 128,
  ) -> np.ndarray:
    decode_sig = next(k for k in self.model_sigs if k.startswith("decode"))
    prefill_sigs = [k for k in self.model_sigs if k.startswith("prefill")]
    prefill_sig = None
    for k in prefill_sigs:
      runner = self.model_interp.get_signature_runner(k)
      inp = runner.get_input_details()
      pos_key = next(x for x in inp if "pos" in x)
      if inp[pos_key]["shape"][-1] == prefill_chunk_size:
        prefill_sig = k
        break
    if prefill_sig is None:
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
    cache_len = int(kv_sample["shape"][2])

    cache = self._init_kv_cache(prefill_sig)
    all_emb = self.embed(np.array([token_ids], dtype=np.int32))
    n_prompt = len(token_ids)

    prefix_len = n_prompt - 1
    pos = 0
    while pos < prefix_len:
      chunk_end = min(pos + p_len, prefix_len)
      valid = chunk_end - pos
      emb_chunk = np.zeros(p_in[p_emb_key]["shape"], dtype=p_in[p_emb_key]["dtype"])
      emb_chunk[:, :valid, :] = all_emb[:, pos:chunk_end, :]
      pos_arr = np.zeros(p_in[p_pos_key]["shape"], dtype=p_in[p_pos_key]["dtype"])
      flat_pos = np.arange(pos, pos + p_len, dtype=np.int64)
      if valid < p_len:
        flat_pos[valid:] = cache_len - 1
      pos_arr[...] = flat_pos.reshape(pos_arr.shape)

      kwargs = dict(cache)
      kwargs[p_emb_key] = emb_chunk
      kwargs[p_pos_key] = pos_arr
      kwargs.update(self._make_mask(p_in, flat_pos, valid, cache_len, sliding_window))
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

    step_pos = n_prompt - 1
    pos_arr = np.array([step_pos], dtype=d_in[d_pos_key]["dtype"]).reshape(
        d_in[d_pos_key]["shape"]
    )
    kwargs = dict(cache)
    kwargs[d_emb_key] = all_emb[:, step_pos : step_pos + 1, :].astype(
        d_in[d_emb_key]["dtype"]
    ).reshape(d_in[d_emb_key]["shape"])
    kwargs[d_pos_key] = pos_arr
    kwargs.update(
        self._make_mask(d_in, np.array([step_pos], dtype=np.int64), 1, cache_len, sliding_window)
    )
    if "param_tensor" in d_in:
      pt = np.zeros(d_in["param_tensor"]["shape"], dtype=d_in["param_tensor"]["dtype"])
      pt[..., 0] = step_pos
      pt[..., 1] = step_pos + 1
      pt[..., 3] = 1
      kwargs["param_tensor"] = pt
    out = decode_runner(**kwargs)
    logits_key = next(k for k in out if "logit" in k)
    return np.asarray(out[logits_key], dtype=np.float32).reshape(-1)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--model-tflite", required=True)
  ap.add_argument("--embedder-tflite", required=True)
  ap.add_argument("--rendered-eval", required=True)
  ap.add_argument("--hf-logits-npz", required=True)
  ap.add_argument("--out-dir", required=True)
  ap.add_argument("--tag", default="int4_c8192")
  ap.add_argument("--num-threads", type=int, default=16)
  ap.add_argument("--sliding-window", type=int, default=2048)
  ap.add_argument("--prefill-chunk", type=int, default=128)
  args = ap.parse_args()

  os.makedirs(args.out_dir, exist_ok=True)
  rendered = json.load(open(args.rendered_eval, encoding="utf-8"))
  hf_npz = np.load(args.hf_logits_npz)
  ref_sdpa = hf_npz["sdpa"].astype(np.float32)

  t0 = time.time()
  runner = RawTFLiteLogitsRunner(
      args.model_tflite, args.embedder_tflite, num_threads=args.num_threads
  )
  print(f"Interpreters loaded in {time.time()-t0:.1f}s", flush=True)

  cand_all = []
  rows = []
  for idx, item in enumerate(rendered["logits"]):
    tp = time.time()
    lg = runner.first_token_logits(
        item["token_ids"],
        sliding_window=args.sliding_window,
        prefill_chunk_size=args.prefill_chunk,
    )
    cand_all.append(lg)
    m = em.compare_logits_pair(ref_sdpa[idx], lg)
    m["id"] = item["id"]
    m["elapsed_sec"] = round(time.time() - tp, 2)
    rows.append(m)
    print(
        f"  [{idx+1:02d}/{len(rendered['logits'])}] {item['id']} "
        f"(len={len(item['token_ids'])}): top1={m['top1_match']} top5={m['top5_overlap']:.2f} "
        f"kl={m['kl_ref_cand']:.4f} r={m['pearson_r']:.4f} nan={m['nan_inf']} ({m['elapsed_sec']}s)",
        flush=True,
    )

  cand_arr = np.stack(cand_all, axis=0).astype(np.float16)
  np.savez_compressed(
      os.path.join(args.out_dir, f"litert_{args.tag}_logits.npz"),
      logits=cand_arr,
  )

  summary = {
      "tag": args.tag,
      "n_prompts": len(rows),
      "top1_match_rate": sum(r["top1_match"] for r in rows) / len(rows),
      "top5_overlap_mean": float(np.mean([r["top5_overlap"] for r in rows])),
      "kl_mean": float(np.mean([r["kl_ref_cand"] for r in rows])),
      "pearson_mean": float(np.mean([r["pearson_r"] for r in rows])),
      "nan_inf_total": sum(r["nan_inf"] for r in rows),
      "per_prompt": rows,
  }
  out_json = os.path.join(args.out_dir, f"litert_{args.tag}_logits_summary.json")
  with open(out_json, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
  print("\nSUMMARY:", {k: v for k, v in summary.items() if k != "per_prompt"}, flush=True)


if __name__ == "__main__":
  main()
