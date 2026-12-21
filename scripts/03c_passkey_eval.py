#!/usr/bin/env python3
"""Long-context passkey retrieval test (1k / 4k / 7k within cache=8192) for LiteRT-LM & llama.cpp.

Tests distances both inside (<= 2048) and BEYOND (> 2048) the sliding_window=2048 boundary,
directly validating the 13 NoPE full-attention layers and FP16 GPU stability past pos 2048.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import time
import urllib.request


FILLER_SENTENCE = (
    "The grass is green. The sky is blue. The sun is yellow. "
    "Here we go. There and back again. "
)


def build_passkey_prompt(
    tokenizer_fn,
    target_tokens: int,
    position: str,
    passkey: str,
) -> tuple[str, int, int]:
  """Build a Muse-Glimmer chat prompt with a 6-digit passkey at start/middle/end."""
  sys_prefix = (
      "<|start|>system<|message|>You are a helpful assistant.\n"
      "Reasoning: low<|eot|><|start|>user<|message|>"
      "There is an important info hidden inside a lot of irrelevant text. "
      "Find it and memorize it. I will quiz you about the important information there.\n\n"
  )
  needle = f"\nThe pass key is {passkey}. Remember it. {passkey} is the pass key.\n"
  suffix = (
      "\n\nWhat is the pass key? Reply ONLY with the 6-digit number."
      "<|eot|><|start|>assistant"
  )

  base_toks = len(tokenizer_fn(sys_prefix + needle + suffix))
  filler_unit_toks = max(1, len(tokenizer_fn(FILLER_SENTENCE)))
  n_units = max(4, (target_tokens - base_toks) // filler_unit_toks)

  if position == "start":
    before = max(1, int(n_units * 0.08))
  elif position == "middle":
    before = n_units // 2
  else:  # end
    before = max(1, int(n_units * 0.92))
  after = max(1, n_units - before)

  prefix_part = sys_prefix + (FILLER_SENTENCE * before) + needle
  after_part = (FILLER_SENTENCE * after) + suffix
  full_prompt = prefix_part + after_part
  total_toks = len(tokenizer_fn(full_prompt))
  dist_from_end = len(tokenizer_fn(after_part))
  return full_prompt, total_toks, dist_from_end


def run_litert_passkey(args, cases: list[dict]) -> list[dict]:
  import litert_lm

  backend = {
      "gpu": litert_lm.Backend.GPU,
      "cpu": litert_lm.Backend.CPU,
  }[args.backend]()
  engine_kwargs = {
      "backend": backend,
      "max_num_tokens": args.max_num_tokens,
      "enable_benchmark": True,
  }
  if args.activation_data_type == "fp32":
    engine_kwargs["activation_data_type"] = litert_lm.ActivationDataType.FLOAT32
  elif args.activation_data_type == "fp16":
    engine_kwargs["activation_data_type"] = litert_lm.ActivationDataType.FLOAT16
  if args.ringbuffers_local_attention == "true":
    engine_kwargs["use_ringbuffers_local_attention"] = True
  elif args.ringbuffers_local_attention == "false":
    engine_kwargs["use_ringbuffers_local_attention"] = False

  engine = litert_lm.Engine(args.litert_model, **engine_kwargs)
  sampler = litert_lm.SamplerConfig(top_k=1, top_p=1.0, temperature=0.0, seed=42)
  out = []
  for idx, c in enumerate(cases, 1):
    t0 = time.time()
    sess = engine.create_session(
        apply_prompt_template=False,
        sampler_config=sampler,
        max_output_tokens=args.max_output_tokens,
    )
    sess.run_prefill([c["prompt"]])
    dec = sess.run_decode()
    raw = dec.texts[0] if hasattr(dec, "texts") else str(dec)
    binfo = sess.get_benchmark_info()
    prefill_n = getattr(binfo, "last_prefill_token_count", None)
    sess.close()
    has_eom = "<|eom|>" in raw
    ans = raw.split("<|eom|>", 1)[1] if has_eom else ""
    strict_correct = bool(has_eom and re.search(rf"(?<!\d){re.escape(c['passkey'])}(?!\d)", ans))
    raw_contains = c["passkey"] in raw
    row = {
        "length_label": c["length_label"],
        "position": c["position"],
        "trial": c["trial"],
        "passkey": c["passkey"],
        "approx_total_tokens": c["total_tokens"],
        "actual_prefill_tokens": prefill_n,
        "distance_from_end_tokens": c["dist_from_end"],
        "beyond_sliding_window_2048": c["dist_from_end"] > 2048,
        "strict_final_answer_correct": strict_correct,
        "raw_contains_key": raw_contains,
        "correct": strict_correct,
        "elapsed_sec": round(time.time() - t0, 2),
        "raw_tail": raw[-200:],
    }
    out.append(row)
    print(
        f"  [LiteRT {args.backend} {idx:02d}/{len(cases)}] {c['length_label']} {c['position']} "
        f"dist={c['dist_from_end']} (>2048={c['dist_from_end']>2048}) prefill={prefill_n} "
        f"correct={correct} ({row['elapsed_sec']}s)",
        flush=True,
    )
  engine.close()
  return out


def run_llamacpp_passkey(args, cases: list[dict]) -> list[dict]:
  port = 18091
  cmd = [
      args.llama_server,
      "-m", args.gguf,
      "-ngl", "999",
      "-fa", "on",
      "-c", str(args.max_num_tokens),
      "--port", str(port),
      "--host", "127.0.0.1",
      "-np", "1",
      "--special",
  ]
  srv = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
  try:
    t0 = time.time()
    while time.time() - t0 < 120:
      try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
          if r.status == 200:
            break
      except Exception:
        time.sleep(0.5)
    out = []
    for idx, c in enumerate(cases, 1):
      tg = time.time()
      req = urllib.request.Request(
          f"http://127.0.0.1:{port}/completion",
          data=json.dumps({
              "prompt": c["prompt"],
              "n_predict": 160,
              "temperature": 0.0,
              "top_k": 1,
              "seed": 42,
              "cache_prompt": False,
          }).encode("utf-8"),
          headers={"Content-Type": "application/json"},
          method="POST",
      )
      with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
      raw = data.get("content", "")
      tm = data.get("timings", {})
      has_eom = "<|eom|>" in raw
      ans = raw.split("<|eom|>", 1)[1] if has_eom else ""
      strict_correct = bool(has_eom and re.search(rf"(?<!\d){re.escape(c['passkey'])}(?!\d)", ans))
      raw_contains = c["passkey"] in raw
      row = {
          "length_label": c["length_label"],
          "position": c["position"],
          "trial": c["trial"],
          "passkey": c["passkey"],
          "approx_total_tokens": c["total_tokens"],
          "actual_prefill_tokens": tm.get("prompt_n"),
          "distance_from_end_tokens": c["dist_from_end"],
          "beyond_sliding_window_2048": c["dist_from_end"] > 2048,
          "strict_final_answer_correct": strict_correct,
          "raw_contains_key": raw_contains,
          "correct": strict_correct,
          "elapsed_sec": round(time.time() - tg, 2),
          "raw_tail": raw[-200:],
      }
      out.append(row)
      print(
          f"  [llama.cpp {idx:02d}/{len(cases)}] {c['length_label']} {c['position']} "
          f"dist={c['dist_from_end']} (>2048={c['dist_from_end']>2048}) prefill={tm.get('prompt_n')} "
          f"correct={correct} ({row['elapsed_sec']}s)",
          flush=True,
      )
    return out
  finally:
    srv.terminate()
    try:
      srv.wait(timeout=10)
    except Exception:
      srv.kill()


def summarize(rows: list[dict]) -> dict:
  by_cell: dict[str, dict] = {}
  for r in rows:
    key = f"{r['length_label']}_{r['position']}"
    cell = by_cell.setdefault(
        key,
        {
            "length": r["length_label"],
            "position": r["position"],
            "beyond_2048": r["beyond_sliding_window_2048"],
            "correct": 0,
            "total": 0,
            "mean_dist": [],
        },
    )
    cell["total"] += 1
    cell["correct"] += int(r["correct"])
    cell["mean_dist"].append(r["distance_from_end_tokens"])
  for cell in by_cell.values():
    cell["mean_dist"] = round(sum(cell["mean_dist"]) / len(cell["mean_dist"]), 1)
    cell["accuracy"] = round(cell["correct"] / cell["total"], 4)
  beyond = [r for r in rows if r["beyond_sliding_window_2048"]]
  within = [r for r in rows if not r["beyond_sliding_window_2048"]]
  return {
      "overall_correct": sum(r["correct"] for r in rows),
      "overall_total": len(rows),
      "beyond_2048_correct": sum(r["correct"] for r in beyond),
      "beyond_2048_total": len(beyond),
      "within_2048_correct": sum(r["correct"] for r in within),
      "within_2048_total": len(within),
      "by_cell": list(by_cell.values()),
  }


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--litert-model", required=True)
  ap.add_argument("--gguf", default=None)
  ap.add_argument("--llama-server", default=None)
  ap.add_argument("--backend", default="gpu")
  ap.add_argument("--activation-data-type", choices=["auto", "fp16", "fp32"], default="auto")
  ap.add_argument("--ringbuffers-local-attention", choices=["auto", "true", "false"], default="auto")
  ap.add_argument("--max-num-tokens", type=int, default=8192)
  ap.add_argument("--max-output-tokens", type=int, default=512)
  ap.add_argument("--trials", type=int, default=3)
  ap.add_argument("--out-json", required=True)
  args = ap.parse_args()

  import litert_lm

  # Use LiteRT-LM's own tokenizer to size prompts accurately
  eng_tok = litert_lm.Engine(
      args.litert_model,
      backend=litert_lm.Backend.GPU() if args.backend == "gpu" else litert_lm.Backend.CPU(),
      max_num_tokens=512,
  )
  rng = random.Random(20261221)
  cases = []
  for label, tgt_toks in [("1k", 1024), ("4k", 4096), ("7k", 7168)]:
    for pos in ["start", "middle", "end"]:
      for trial in range(1, args.trials + 1):
        pk = f"{rng.randint(100000, 999999)}"
        prompt, tot, dist = build_passkey_prompt(eng_tok.tokenize, tgt_toks, pos, pk)
        cases.append({
            "length_label": label,
            "target_tokens": tgt_toks,
            "position": pos,
            "trial": trial,
            "passkey": pk,
            "prompt": prompt,
            "total_tokens": tot,
            "dist_from_end": dist,
        })
  eng_tok.close()

  print(f"Built {len(cases)} passkey cases (1k/4k/7k x start/middle/end x {args.trials} trials)", flush=True)
  litert_rows = run_litert_passkey(args, cases)
  llama_rows = None
  if args.gguf and args.llama_server and os.path.exists(args.llama_server):
    llama_rows = run_llamacpp_passkey(args, cases)

  report = {
      "max_num_tokens": args.max_num_tokens,
      "scope_note": "cache_length=8192 build; 1k/4k/7k tested (4k start and 7k start/middle exceed sliding_window=2048; 4k middle is inside). 16k and 30k are out of scope for cache=8192.",
      "litert_gpu": {
          "summary": summarize(litert_rows),
          "trials": litert_rows,
      },
      "llamacpp_q4k": (
          {"summary": summarize(llama_rows), "trials": llama_rows}
          if llama_rows is not None
          else None
      ),
  }
  os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
  with open(args.out_json, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)
  print("\nLiteRT GPU Passkey Summary:", json.dumps(report["litert_gpu"]["summary"], indent=2))
  if report["llamacpp_q4k"]:
    print("\nllama.cpp Q4_K Passkey Summary:", json.dumps(report["llamacpp_q4k"]["summary"], indent=2))


if __name__ == "__main__":
  main()
