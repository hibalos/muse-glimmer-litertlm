#!/usr/bin/env python3
"""Phase 3 HF BF16 reference runner (eager vs sdpa noise floor, teacher-forced PPL,
greedy 21-prompt generation, and long-context passkey reference).

Runs cleanly on any single 80GB+ NVIDIA GPU (e.g., RTX PRO 6000 96GB / H100 80GB).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib.util

spec = importlib.util.spec_from_file_location(
    "eval_metrics", str(Path(__file__).resolve().parent / "03_eval_metrics.py")
)
em = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(em)


def render_prompt(tok, prompt_text: str) -> tuple[str, list[int]]:
  rendered = tok.apply_chat_template(
      [{"role": "user", "content": prompt_text}],
      add_generation_prompt=True,
      tokenize=False,
      reasoning_effort="low",
      current_date="2026-01-01",
  )
  ids = tok.encode(rendered, add_special_tokens=False)
  return rendered, ids


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--model-dir", required=True)
  ap.add_argument("--prompts", required=True)
  ap.add_argument("--passages", required=True)
  ap.add_argument("--out-dir", required=True)
  ap.add_argument("--max-new-tokens", type=int, default=1024)
  ap.add_argument(
      "--weights-uri",
      default=None,
      help="Optional remote URI prefix for fast parallel SafetensorsStreamer loading.",
  )
  args = ap.parse_args()

  os.makedirs(args.out_dir, exist_ok=True)
  t0 = time.time()

  print(f"=== Loading tokenizer from {args.model_dir} ===", flush=True)
  tok = transformers.AutoTokenizer.from_pretrained(args.model_dir)
  prompts = [json.loads(line) for line in open(args.prompts, encoding="utf-8") if line.strip()]
  logits_prompts = [p for p in prompts if p["suite"] == "logits"]
  gen_prompts = [p for p in prompts if p["suite"] == "gen"]
  passages = json.load(open(args.passages, encoding="utf-8"))

  # Pre-render all prompts with identical settings so every engine uses exact same token IDs
  rendered_pack = {"logits": [], "gen": [], "passages": {}}
  for p in logits_prompts:
    rtxt, rids = render_prompt(tok, p["prompt"])
    rendered_pack["logits"].append({**p, "rendered": rtxt, "token_ids": rids})
  for p in gen_prompts:
    rtxt, rids = render_prompt(tok, p["prompt"])
    rendered_pack["gen"].append({**p, "rendered": rtxt, "token_ids": rids})
  for dom, d in passages.items():
    p_ids = tok.encode(d["prefix"], add_special_tokens=False)
    full_ids = tok.encode(d["prefix"] + d["target"], add_special_tokens=False)
    t_ids = full_ids[len(p_ids) :]
    rendered_pack["passages"][dom] = {
        "prefix": d["prefix"],
        "target": d["target"],
        "prefix_ids": p_ids,
        "full_ids": full_ids,
        "target_ids": t_ids,
    }
  with open(os.path.join(args.out_dir, "rendered_eval.json"), "w", encoding="utf-8") as f:
    json.dump(rendered_pack, f, ensure_ascii=False, indent=2)
  print(
      f"Rendered {len(logits_prompts)} logits + {len(gen_prompts)} gen prompts + "
      f"{len(passages)} scoring passages.",
      flush=True,
  )

  # Load full BF16 model cleanly onto GPU (no zero-buffer fallbacks)
  print("=== Loading MuseGlimmerForConditionalGeneration (BF16, SDPA) ===", flush=True)
  if args.weights_uri:
    from runai_model_streamer import SafetensorsStreamer

    cfg = transformers.AutoConfig.from_pretrained(args.model_dir, local_files_only=True)
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
      model = transformers.MuseGlimmerForConditionalGeneration(cfg)
    index = json.load(open(os.path.join(args.model_dir, "model.safetensors.index.json")))
    shards = sorted(set(index["weight_map"].values()))
    uris = [f"{args.weights_uri.rstrip('/')}/{s}" for s in shards]
    os.environ.setdefault("RUNAI_STREAMER_CONCURRENCY", "32")
    with SafetensorsStreamer() as streamer:
      streamer.stream_files(uris)
      loaded_n = 0
      for name, tensor in streamer.get_tensors():
        parts = name.split(".")
        mod = model
        for p in parts[:-1]:
          mod = getattr(mod, p)
        attr = parts[-1]
        t_gpu = tensor.to(device="cuda:0", dtype=torch.bfloat16)
        if attr in mod._parameters:
          mod._parameters[attr] = torch.nn.Parameter(t_gpu, requires_grad=False)
        elif attr in mod._buffers:
          mod._buffers[attr] = t_gpu
        loaded_n += 1
        if loaded_n % 300 == 0:
          print(f"  streamed {loaded_n} tensors ({time.time()-t0:.1f}s)", flush=True)
    # Properly re-instantiate non-persistent buffers (e.g. rotary_emb.inv_freq) — NEVER zero-fill!
    lm = model.model.language_model
    for name, mod in lm.named_modules():
      meta_bufs = [k for k, b in mod._buffers.items() if b is not None and b.device.type == "meta"]
      if meta_bufs:
        fresh = type(mod)(cfg.text_config)
        for k in meta_bufs:
          val = fresh._buffers[k].to("cuda:0")
          assert torch.isfinite(val).all() and val.abs().sum().item() > 0, (
              f"Invalid materialized buffer {name}.{k}"
          )
          mod._buffers[k] = val
    # Assert zero meta tensors remain in text model or lm_head
    leftover = [n for n, t in list(lm.named_parameters()) + list(lm.named_buffers()) if t.device.type == "meta"]
    assert not leftover, f"Meta tensors left in lm: {leftover[:5]}"
    assert model.lm_head.weight.device.type != "meta", "lm_head still on meta"
    assert torch.isfinite(lm.rotary_emb.inv_freq).all() and lm.rotary_emb.inv_freq.abs().sum().item() > 0
  else:
    model = transformers.MuseGlimmerForConditionalGeneration.from_pretrained(
        args.model_dir,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    )
  model.eval()
  vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
  print(f"Loaded in {time.time()-t0:.1f}s, GPU allocated={vram_gb:.2f} GiB", flush=True)

  # 1. First-token logits on 24 prompts: SDPA vs Eager (BF16 noise floor)
  print("\n=== 1. First-token logits: HF BF16 SDPA vs Eager ===", flush=True)
  sdpa_logits_list = []
  eager_logits_list = []

  model.set_attn_implementation("sdpa")
  for item in rendered_pack["logits"]:
    ids = torch.tensor([item["token_ids"]], dtype=torch.long, device="cuda")
    with torch.no_grad():
      out = model(input_ids=ids, use_cache=False)
      lg = out.logits[0, -1].float().cpu().numpy()
    sdpa_logits_list.append(lg)

  model.set_attn_implementation("eager")
  for item in rendered_pack["logits"]:
    ids = torch.tensor([item["token_ids"]], dtype=torch.long, device="cuda")
    with torch.no_grad():
      out = model(input_ids=ids, use_cache=False)
      lg = out.logits[0, -1].float().cpu().numpy()
    eager_logits_list.append(lg)

  noise_floor_rows = []
  for item, l_e, l_s in zip(rendered_pack["logits"], eager_logits_list, sdpa_logits_list):
    m = em.compare_logits_pair(l_e, l_s)
    m["id"] = item["id"]
    m["prompt_tokens"] = len(item["token_ids"])
    noise_floor_rows.append(m)

  noise_floor_summary = {
      "n_prompts": len(noise_floor_rows),
      "top1_match_rate": sum(r["top1_match"] for r in noise_floor_rows) / len(noise_floor_rows),
      "top5_overlap_mean": float(np.mean([r["top5_overlap"] for r in noise_floor_rows])),
      "kl_mean": float(np.mean([r["kl_ref_cand"] for r in noise_floor_rows])),
      "pearson_mean": float(np.mean([r["pearson_r"] for r in noise_floor_rows])),
      "nan_inf_total": sum(r["nan_inf"] for r in noise_floor_rows),
      "per_prompt": noise_floor_rows,
  }
  print("HF BF16 Eager vs SDPA noise floor:", {k: v for k, v in noise_floor_summary.items() if k != "per_prompt"}, flush=True)

  # Save float16 reference logits (24 x 202048 x 2 bytes = ~9.7 MB)
  np.savez_compressed(
      os.path.join(args.out_dir, "hf_bf16_logits.npz"),
      ids=np.array([x["id"] for x in rendered_pack["logits"]]),
      sdpa=np.stack(sdpa_logits_list).astype(np.float16),
      eager=np.stack(eager_logits_list).astype(np.float16),
  )

  # 2. Teacher-forced per-token log-likelihood & PPL (SDPA)
  print("\n=== 2. Teacher-forced log-likelihood & PPL ===", flush=True)
  model.set_attn_implementation("sdpa")
  ppl_results = {}
  for dom, d in rendered_pack["passages"].items():
    full_ids = d["full_ids"]
    p_len = len(d["prefix_ids"])
    # Prepend BOS to match LiteRT-LM default if needed; record BOTH with & without BOS
    for bos_flag in [False, True]:
      seq = ([200000] + full_ids) if bos_flag else full_ids
      offset = (p_len + 1) if bos_flag else p_len
      t_in = torch.tensor([seq], dtype=torch.long, device="cuda")
      with torch.no_grad():
        logits = model(input_ids=t_in, use_cache=False).logits[0].float()
        log_probs = F.log_softmax(logits[:-1], dim=-1)
        targets = t_in[0, 1:]
        tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1).cpu().numpy()
      # Target tokens start at index `offset` in seq -> predicted from `offset - 1`
      target_lp = tok_lp[offset - 1 :]
      mean_lp = float(np.mean(target_lp))
      ppl = float(math.exp(-mean_lp))
      key = f"{dom}_{'bos' if bos_flag else 'nobos'}"
      ppl_results[key] = {
          "n_target_tokens": len(target_lp),
          "mean_logprob": round(mean_lp, 6),
          "sum_logprob": round(float(np.sum(target_lp)), 4),
          "ppl": round(ppl, 4),
          "token_logprobs": [round(float(x), 5) for x in target_lp],
      }
      print(f"  {key}: n={len(target_lp)}, mean_lp={mean_lp:.5f}, ppl={ppl:.4f}", flush=True)

  # 3. Greedy generation on 21 prompts (max_new_tokens=1024, EOS=[200001, 200008])
  print("\n=== 3. Greedy generation (21 prompts, max_new_tokens=1024) ===", flush=True)
  gen_outputs = []
  gen_metrics = []
  eos_ids = [200001, 200008]
  for idx, item in enumerate(rendered_pack["gen"], 1):
    ids = torch.tensor([item["token_ids"]], dtype=torch.long, device="cuda")
    t_g = time.time()
    with torch.no_grad():
      out_ids = model.generate(
          input_ids=ids,
          max_new_tokens=args.max_new_tokens,
          do_sample=False,
          eos_token_id=eos_ids,
          pad_token_id=200018,
      )
    new_ids = out_ids[0, ids.shape[1] :].tolist()
    stopped = len(new_ids) > 0 and new_ids[-1] in eos_ids
    raw_text = tok.decode(new_ids, skip_special_tokens=False)
    m = em.evaluate_generation(item, raw_text, stopped_cleanly=stopped)
    m["gen_tokens"] = len(new_ids)
    m["elapsed_sec"] = round(time.time() - t_g, 2)
    gen_metrics.append(m)
    gen_outputs.append({
        "id": item["id"],
        "category": item["category"],
        "prompt": item["prompt"],
        "gen_token_ids": new_ids,
        "raw_text": raw_text,
        "metrics": m,
    })
    print(
        f"  [{idx:02d}/21] {item['id']}: tok={len(new_ids)} stop={stopped} "
        f"rep_fail={m['repetition_fail']} extra={m.get('code_check') or m.get('cjk_ratio') or m.get('math_contains_expected')}",
        flush=True,
    )

  with open(os.path.join(args.out_dir, "hf_bf16_generations.jsonl"), "w", encoding="utf-8") as f:
    for row in gen_outputs:
      f.write(json.dumps(row, ensure_ascii=False) + "\n")

  summary = {
      "hardware": torch.cuda.get_device_name(0),
      "transformers_version": transformers.__version__,
      "torch_version": torch.__version__,
      "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
      "noise_floor_eager_vs_sdpa": noise_floor_summary,
      "teacher_forced_ppl": {
          k: {kk: vv for kk, vv in v.items() if kk != "token_logprobs"}
          for k, v in ppl_results.items()
      },
      "generation_summary": {
          "total": len(gen_metrics),
          "garbled_count": sum(m["garbled_ufffd"] for m in gen_metrics),
          "repetition_fail_count": sum(m["repetition_fail"] for m in gen_metrics),
          "stop_rate": sum(m["stopped_cleanly"] for m in gen_metrics) / len(gen_metrics),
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
          "per_prompt": gen_metrics,
      },
  }
  with open(os.path.join(args.out_dir, "hf_bf16_ppl_full.json"), "w", encoding="utf-8") as f:
    json.dump(ppl_results, f, indent=2)
  with open(os.path.join(args.out_dir, "hf_bf16_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

  print("\n=== HF BF16 REFERENCE COMPLETE ===", flush=True)
  print(json.dumps(summary["generation_summary"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
  main()
