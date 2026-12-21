#!/usr/bin/env python3
"""Regrade saved llama.cpp generation token IDs with special tokens preserved,
and compute auxiliary single-character-run diagnostics for HF BF16 generations.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
from pathlib import Path


def bytes_to_unicode() -> dict[str, int]:
  bs = (
      list(range(ord("!"), ord("~") + 1))
      + list(range(ord("¡"), ord("¬") + 1))
      + list(range(ord("®"), ord("ÿ") + 1))
  )
  cs = bs[:]
  n = 0
  for b in range(256):
    if b not in bs:
      bs.append(b)
      cs.append(256 + n)
      n += 1
  return dict(zip([chr(c) for c in cs], bs))


def decode_ids_keep_special(ids: list[int], tok_json: dict) -> str:
  id2tok = {v: k for k, v in tok_json["model"]["vocab"].items()}
  special_ids = {}
  for at in tok_json.get("added_tokens", []):
    id2tok[at["id"]] = at["content"]
    special_ids[at["id"]] = at["content"]
  u2b = bytes_to_unicode()
  parts = []
  buf = bytearray()
  for tid in ids:
    if tid in special_ids:
      if buf:
        parts.append(buf.decode("utf-8", errors="replace"))
        buf.clear()
      parts.append(special_ids[tid])
    else:
      for ch in id2tok.get(tid, ""):
        if ch in u2b:
          buf.append(u2b[ch])
        else:
          if buf:
            parts.append(buf.decode("utf-8", errors="replace"))
            buf.clear()
          parts.append(ch)
  if buf:
    parts.append(buf.decode("utf-8", errors="replace"))
  return "".join(parts)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--tokenizer-json", required=True)
  ap.add_argument("--rendered-eval", required=True)
  ap.add_argument("--hf-generations", required=True)
  ap.add_argument("--llamacpp-generations", required=True)
  ap.add_argument("--out-llamacpp-json", required=True)
  ap.add_argument("--out-hf-aux-json", required=True)
  args = ap.parse_args()

  spec = importlib.util.spec_from_file_location(
      "eval_metrics", str(Path(__file__).resolve().parent / "03_eval_metrics.py")
  )
  em = importlib.util.module_from_spec(spec)
  assert spec.loader is not None
  spec.loader.exec_module(em)

  tok_json = json.load(open(args.tokenizer_json, encoding="utf-8"))
  rendered = json.load(open(args.rendered_eval, encoding="utf-8"))
  item_map = {x["id"]: x for x in rendered["gen"]}
  hf_rows = [json.loads(l) for l in open(args.hf_generations, encoding="utf-8") if l.strip()]
  hf_map = {r["id"]: r for r in hf_rows}

  regraded = []
  for line in open(args.llamacpp_generations, encoding="utf-8"):
    if not line.strip():
      continue
    row = json.loads(line)
    ids = row["gen_token_ids"]
    decoded = decode_ids_keep_special(ids, tok_json)
    m = em.evaluate_generation(
        item_map[row["id"]],
        decoded,
        stopped_cleanly=len(ids) < 1024,
        gen_token_ids=ids,
        hf_token_ids=hf_map[row["id"]]["gen_token_ids"],
    )
    m["gen_tokens"] = len(ids)
    regraded.append(m)

  ll_summary = {
      "note": "Reconstructed with special tokens preserved from exact saved gen_token_ids (correcting llama-server stripped content and stop_type parser artifact).",
      "total": len(regraded),
      "garbled_count": sum(m["garbled_ufffd"] for m in regraded),
      "repetition_fail_count": sum(m["repetition_fail"] for m in regraded),
      "stop_rate": round(sum(m["stopped_cleanly"] for m in regraded) / len(regraded), 4),
      "stopped_count": sum(m["stopped_cleanly"] for m in regraded),
      "min_ja_cjk_ratio": min(m["cjk_ratio"] for m in regraded if "cjk_ratio" in m),
      "mean_ja_cjk_ratio": round(
          sum(m["cjk_ratio"] for m in regraded if "cjk_ratio" in m)
          / sum(1 for m in regraded if "cjk_ratio" in m),
          4,
      ),
      "code_ast_ok": sum(1 for m in regraded if m.get("code_check", {}).get("ast_ok")),
      "code_asserts_passed": sum(
          1 for m in regraded if m.get("code_check", {}).get("asserts_passed")
      ),
      "math_correct": sum(1 for m in regraded if m.get("math_contains_expected")),
      "max_nonspace_char_run_overall": max(m["max_nonspace_char_run"] for m in regraded),
  }
  with open(args.out_llamacpp_json, "w", encoding="utf-8") as f:
    json.dump({"summary": ll_summary, "per_prompt": regraded}, f, indent=2, ensure_ascii=False)

  hf_aux = []
  for r in hf_rows:
    mcr = max((len(m.group(0)) for m in re.finditer(r"(\S)\1*", r["raw_text"])), default=0)
    hf_aux.append({"id": r["id"], "max_nonspace_char_run": mcr})
  with open(args.out_hf_aux_json, "w", encoding="utf-8") as f:
    json.dump(
        {
            "max_nonspace_char_run_overall": max(x["max_nonspace_char_run"] for x in hf_aux),
            "per_prompt": hf_aux,
        },
        f,
        indent=2,
        ensure_ascii=False,
    )


if __name__ == "__main__":
  main()
