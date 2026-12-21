#!/usr/bin/env python3
"""Phase 3 LiteRT-LM evaluation runner:
1. Teacher-forced log-likelihood & PPL via `session.run_text_scoring(..., store_token_lengths=True)`
   compared directly against HF BF16 reference (`hf_bf16_ppl_full.json`).
2. Greedy generation on all 21 prompts (using pre-rendered HF prompts, `apply_prompt_template=False`,
   `top_k=1`, max 1024 tokens) graded with `03_eval_metrics.py` and compared token-for-token vs HF BF16.
3. Optional raw TFLite first-token logits on 24 prompts (padding-safe N-1 prefill + decode)
   compared against `hf_bf16_logits.npz`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
spec = importlib.util.spec_from_file_location(
    "eval_metrics", str(Path(__file__).resolve().parent / "03_eval_metrics.py")
)
em = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(em)


def run_scoring_and_generation(args) -> None:
  import litert_lm

  rendered = json.load(open(args.rendered_eval, encoding="utf-8"))
  hf_gen_map = {}
  if args.hf_generations and os.path.exists(args.hf_generations):
    for line in open(args.hf_generations, encoding="utf-8"):
      if line.strip():
        row = json.loads(line)
        hf_gen_map[row["id"]] = row

  backend_map = {
      "cpu": litert_lm.Backend.CPU,
      "gpu": litert_lm.Backend.GPU,
      "npu": litert_lm.Backend.NPU,
  }
  backend = backend_map[args.backend]()
  print(
      f"=== Initializing LiteRT-LM Engine ({args.model}, backend={args.backend}, max_tokens={args.max_num_tokens}) ===",
      flush=True,
  )
  t_init0 = time.time()
  engine = litert_lm.Engine(
      args.model,
      backend=backend,
      max_num_tokens=args.max_num_tokens,
      enable_benchmark=True,
  )
  init_sec = round(time.time() - t_init0, 2)
  print(f"Engine initialized in {init_sec}s", flush=True)

  # 1. Teacher-forced scoring via run_text_scoring
  scoring_results = {}
  if not args.skip_scoring:
    print("\n=== 1. Teacher-forced scoring (run_text_scoring) ===", flush=True)
    for dom, d in rendered["passages"].items():
      try:
        sess = engine.create_session(apply_prompt_template=False)
        sess.run_prefill([d["prefix"]])
        res = sess.run_text_scoring(
            target_text=[d["target"]],
            store_token_lengths=True,
        )
        sb = sess.get_benchmark_info() if hasattr(sess, "get_benchmark_info") else None
        prefill_cnt = getattr(sb, "last_prefill_token_count", None) if sb else None
        tok_scores = None
        if getattr(res, "token_scores", None):
          tok_scores = [float(x) for x in res.token_scores[0]]
        score_val = float(res.scores[0]) if getattr(res, "scores", None) else None
        tok_len = int(res.token_lengths[0]) if getattr(res, "token_lengths", None) else None
        if tok_scores:
          mean_lp = float(np.mean(tok_scores))
        elif score_val is not None and tok_len:
          mean_lp = score_val / tok_len if abs(score_val) > 20 else score_val
        else:
          mean_lp = float("nan")
        ppl = float(math.exp(-mean_lp)) if math.isfinite(mean_lp) else float("nan")
        scoring_results[dom] = {
            "prefix_tokens_actual": prefill_cnt,
            "prefix_tokens_expected": len(d["prefix_ids"]),
            "n_target_tokens": tok_len or (len(tok_scores) if tok_scores else None),
            "n_target_tokens_expected": len(d["full_ids"]) - len(d["prefix_ids"]),
            "raw_score": score_val,
            "mean_logprob": round(mean_lp, 6),
            "ppl": round(ppl, 4),
            "has_token_scores": bool(tok_scores),
        }
        print(
            f"  {dom}: prefix={prefill_cnt}/{len(d['prefix_ids'])}, "
            f"target={scoring_results[dom]['n_target_tokens']}/{scoring_results[dom]['n_target_tokens_expected']}, "
            f"mean_lp={mean_lp:.5f}, ppl={ppl:.4f}",
            flush=True,
        )
        sess.close()
      except Exception as exc:
        print(f"  {dom}: ERROR {type(exc).__name__}: {exc}", flush=True)
        scoring_results[dom] = {"error": f"{type(exc).__name__}: {exc}"}

  # 2. Greedy generation on 21 prompts
  gen_outputs = []
  gen_metrics = []
  if not args.skip_generation:
    print("\n=== 2. Greedy generation (21 prompts, top_k=1, max_new_tokens=1024) ===", flush=True)
    sampler_cfg = None
    if hasattr(litert_lm, "SamplerConfig"):
      sampler_cfg = litert_lm.SamplerConfig(top_k=1, top_p=1.0, temperature=0.0, seed=42)

    # Auto-detect whether LiteRT-LM automatically prepends BOS when apply_prompt_template=False
    strip_bos = True
    first_item = rendered["gen"][0]
    first_str = first_item["rendered"]
    if first_str.startswith("<|begin_of_text|>"):
      expected_len = len(first_item["token_ids"])
      s_nobos = first_str[len("<|begin_of_text|>") :]
      probe_kwargs = {"apply_prompt_template": False}
      if sampler_cfg is not None:
        probe_kwargs["sampler_config"] = sampler_cfg
      psess = engine.create_session(**probe_kwargs)
      psess.run_prefill([s_nobos])
      pb = psess.get_benchmark_info() if hasattr(psess, "get_benchmark_info") else None
      cnt_nobos = getattr(pb, "last_prefill_token_count", None) if pb else None
      psess.close()
      if cnt_nobos == expected_len:
        strip_bos = True
      elif cnt_nobos == expected_len - 1:
        strip_bos = False
      print(
          f"  BOS probe: expected={expected_len}, prefill_without_bos_str={cnt_nobos} -> strip_bos={strip_bos}",
          flush=True,
      )

    for idx, item in enumerate(rendered["gen"], 1):
      t_g = time.time()
      kwargs = {
          "apply_prompt_template": False,
          "max_output_tokens": args.max_new_tokens,
      }
      if sampler_cfg is not None:
        kwargs["sampler_config"] = sampler_cfg
      sess = engine.create_session(**kwargs)
      prompt_str = item["rendered"]
      if strip_bos and prompt_str.startswith("<|begin_of_text|>"):
        prompt_in = prompt_str[len("<|begin_of_text|>") :]
      else:
        prompt_in = prompt_str
      sess.run_prefill([prompt_in])
      dec = sess.run_decode()
      raw_text = dec.texts[0] if hasattr(dec, "texts") else str(dec)
      binfo = sess.get_benchmark_info() if hasattr(sess, "get_benchmark_info") else None
      prefill_toks = getattr(binfo, "last_prefill_token_count", None) if binfo else None
      decode_toks = getattr(binfo, "last_decode_token_count", None) if binfo else None
      gen_ids = list(engine.tokenize(raw_text)) if hasattr(engine, "tokenize") else None
      hf_ids = hf_gen_map.get(item["id"], {}).get("gen_token_ids")
      actual_gen_n = decode_toks if decode_toks is not None else (len(gen_ids) if gen_ids is not None else 0)
      stopped = actual_gen_n < args.max_new_tokens
      m = em.evaluate_generation(
          item,
          raw_text,
          stopped_cleanly=stopped,
          gen_token_ids=gen_ids,
          hf_token_ids=hf_ids,
      )
      m["prefill_token_count"] = prefill_toks
      m["expected_prompt_tokens"] = len(item["token_ids"])
      m["gen_tokens"] = actual_gen_n
      m["prefill_tok_s"] = round(float(getattr(binfo, "last_prefill_tokens_per_second", 0.0)), 2) if binfo else None
      m["decode_tok_s"] = round(float(getattr(binfo, "last_decode_tokens_per_second", 0.0)), 2) if binfo else None
      m["ttft_sec"] = round(float(getattr(binfo, "time_to_first_token_in_second", 0.0)), 4) if binfo else None
      m["elapsed_sec"] = round(time.time() - t_g, 2)
      gen_metrics.append(m)
      gen_outputs.append({
          "id": item["id"],
          "category": item["category"],
          "prompt": item["prompt"],
          "gen_token_ids": gen_ids,
          "raw_text": raw_text,
          "metrics": m,
      })
      print(
          f"  [{idx:02d}/21] {item['id']}: prefill={prefill_toks}/{len(item['token_ids'])} "
          f"gen={m['gen_tokens']} stop={stopped} rep_fail={m['repetition_fail']} "
          f"match64={m.get('first64_token_match_rate')} "
          f"extra={m.get('code_check') or m.get('cjk_ratio') or m.get('math_contains_expected')}",
          flush=True,
      )
      sess.close()

  os.makedirs(args.out_dir, exist_ok=True)
  with open(os.path.join(args.out_dir, f"litert_{args.tag}_generations.jsonl"), "w", encoding="utf-8") as f:
    for row in gen_outputs:
      f.write(json.dumps(row, ensure_ascii=False) + "\n")

  summary = {
      "tag": args.tag,
      "backend": args.backend,
      "init_sec": init_sec,
      "bos_token_id": getattr(engine, "bos_token_id", None),
      "eos_token_ids": getattr(engine, "eos_token_ids", None),
      "teacher_forced_scoring": scoring_results,
      "generation_summary": {
          "total": len(gen_metrics),
          "garbled_count": sum(m["garbled_ufffd"] for m in gen_metrics),
          "repetition_fail_count": sum(m["repetition_fail"] for m in gen_metrics),
          "stop_rate": (
              sum(m["stopped_cleanly"] for m in gen_metrics) / len(gen_metrics)
              if gen_metrics
              else None
          ),
          "min_ja_cjk_ratio": min(
              (m["cjk_ratio"] for m in gen_metrics if "cjk_ratio" in m), default=None
          ),
          "code_ast_ok": sum(
              1 for m in gen_metrics if m.get("code_check", {}).get("ast_ok")
          ),
          "code_asserts_passed": sum(
              1 for m in gen_metrics if m.get("code_check", {}).get("asserts_passed")
          ),
          "math_correct": sum(1 for m in gen_metrics if m.get("math_contains_expected")),
          "mean_first64_match": (
              round(
                  float(
                      np.mean([
                          m["first64_token_match_rate"]
                          for m in gen_metrics
                          if "first64_token_match_rate" in m
                      ])
                  ),
                  4,
              )
              if any("first64_token_match_rate" in m for m in gen_metrics)
              else None
          ),
          "per_prompt": gen_metrics,
      },
  }
  out_json = os.path.join(args.out_dir, f"litert_{args.tag}_summary.json")
  with open(out_json, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
  print(f"\n=== SAVED {out_json} ===", flush=True)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--model", required=True)
  ap.add_argument("--rendered-eval", required=True)
  ap.add_argument("--hf-generations", default=None)
  ap.add_argument("--out-dir", required=True)
  ap.add_argument("--backend", choices=["cpu", "gpu", "npu"], default="cpu")
  ap.add_argument("--tag", default="int4_cpu")
  ap.add_argument("--max-num-tokens", type=int, default=8192)
  ap.add_argument("--max-new-tokens", type=int, default=1024)
  ap.add_argument("--skip-scoring", action="store_true")
  ap.add_argument("--skip-generation", action="store_true")
  args = ap.parse_args()
  run_scoring_and_generation(args)


if __name__ == "__main__":
  main()
