#!/usr/bin/env python3
"""Shared evaluation metrics for logits comparison and generation corruption checks."""

from __future__ import annotations

import ast
import math
import re
from typing import Any

import numpy as np


def compare_logits_pair(ref_logits: np.ndarray, cand_logits: np.ndarray) -> dict[str, Any]:
  """Compare two 1D vocab-sized logit vectors."""
  ref = np.asarray(ref_logits, dtype=np.float64).reshape(-1)
  cand = np.asarray(cand_logits, dtype=np.float64).reshape(-1)
  assert ref.shape == cand.shape, f"Shape mismatch: {ref.shape} vs {cand.shape}"

  nan_inf = int(np.sum(~np.isfinite(cand)))
  if nan_inf > 0:
    return {
        "nan_inf": nan_inf,
        "top1_match": False,
        "top5_overlap": 0.0,
        "kl_ref_cand": float("nan"),
        "pearson_r": float("nan"),
        "max_abs_diff": float("nan"),
    }

  top1_ref = int(np.argmax(ref))
  top1_cand = int(np.argmax(cand))
  top5_ref = set(np.argpartition(ref, -5)[-5:].tolist())
  top5_cand = set(np.argpartition(cand, -5)[-5:].tolist())

  # Stable log-softmax for KL(P_ref || P_cand)
  ref_shift = ref - np.max(ref)
  cand_shift = cand - np.max(cand)
  log_p = ref_shift - np.log(np.sum(np.exp(ref_shift)))
  log_q = cand_shift - np.log(np.sum(np.exp(cand_shift)))
  p = np.exp(log_p)
  kl = float(np.sum(p * (log_p - log_q)))

  # Pearson correlation
  rc = ref - np.mean(ref)
  cc = cand - np.mean(cand)
  denom = float(np.linalg.norm(rc) * np.linalg.norm(cc))
  pearson = float(np.dot(rc, cc) / denom) if denom > 0 else float("nan")

  return {
      "nan_inf": 0,
      "top1_match": top1_ref == top1_cand,
      "top1_ref": top1_ref,
      "top1_cand": top1_cand,
      "top5_overlap": len(top5_ref & top5_cand) / 5.0,
      "kl_ref_cand": kl,
      "pearson_r": pearson,
      "max_abs_diff": float(np.max(np.abs(ref - cand))),
  }


def split_thought_and_answer(text: str) -> tuple[str, str]:
  """Split Muse Glimmer output (`to=self ... <|eom|> ... to=user ... <|eot|>`)."""
  thought = ""
  answer = text
  if "<|eom|>" in text:
    parts = text.split("<|eom|>", 1)
    thought = parts[0]
    answer = parts[1]
  # Strip Muse routing markers from visible answer
  for marker in [
      "<|start|>assistant to=user<|message|>",
      "to=user<|message|>",
      "<|message|>",
      "<|eot|>",
      "<|end_of_text|>",
  ]:
    answer = answer.replace(marker, "")
  for marker in ["to=self<|message|>", "<|message|>"]:
    thought = thought.replace(marker, "")
  return thought.strip(), answer.strip()


def cjk_ratio(text: str) -> float:
  chars = [c for c in text if not c.isspace()]
  if not chars:
    return 0.0
  cjk = sum(
      1
      for c in chars
      if (
          "\u3040" <= c <= "\u30ff"
          or "\u4e00" <= c <= "\u9fff"
          or "\u3000" <= c <= "\u303f"
      )
  )
  return cjk / len(chars)


def fourgram_unique_ratio(text: str) -> float:
  # Character 4-grams work cleanly for both Japanese and English
  s = re.sub(r"\s+", " ", text).strip()
  if len(s) < 8:
    return 1.0
  grams = [s[i : i + 4] for i in range(len(s) - 3)]
  return len(set(grams)) / len(grams)


def max_consecutive_identical_lines(text: str) -> int:
  lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
  if not lines:
    return 0
  best = 1
  cur = 1
  for i in range(1, len(lines)):
    if lines[i] == lines[i - 1]:
      cur += 1
      if cur > best:
        best = cur
    else:
      cur = 1
  return best


def extract_python_code(text: str) -> str:
  m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
  if m:
    return m.group(1).strip()
  return text.strip()


def check_code_prompt(answer: str, tests: list[str]) -> dict[str, Any]:
  code = extract_python_code(answer)
  try:
    ast.parse(code)
    ast_ok = True
  except SyntaxError as exc:
    return {"ast_ok": False, "asserts_passed": False, "error": f"SyntaxError: {exc}"}

  ns: dict[str, Any] = {}
  try:
    exec(compile(code, "<gen>", "exec"), ns, ns)  # noqa: S102
    for t in tests:
      exec(compile(t, "<test>", "exec"), ns, ns)  # noqa: S102
    return {"ast_ok": True, "asserts_passed": True, "error": None}
  except Exception as exc:
    return {"ast_ok": True, "asserts_passed": False, "error": f"{type(exc).__name__}: {exc}"}


def evaluate_generation(
    item: dict[str, Any],
    raw_text: str,
    stopped_cleanly: bool,
    gen_token_ids: list[int] | None = None,
    hf_token_ids: list[int] | None = None,
) -> dict[str, Any]:
  thought, answer = split_thought_and_answer(raw_text)
  garbled = "\ufffd" in raw_text
  uniq4 = fourgram_unique_ratio(answer if answer else raw_text)
  max_rep_lines = max_consecutive_identical_lines(raw_text)
  repetition_fail = (uniq4 < 0.3) or (max_rep_lines >= 8)
  tail_slice = raw_text[-160:]
  tail_uniq4 = fourgram_unique_ratio(tail_slice)
  max_nonspace_char_run = max(
      (len(m.group(0)) for m in re.finditer(r"(\S)\1*", raw_text)),
      default=0,
  )

  res: dict[str, Any] = {
      "id": item["id"],
      "category": item["category"],
      "stopped_cleanly": stopped_cleanly,
      "garbled_ufffd": garbled,
      "fourgram_unique_ratio": round(uniq4, 4),
      "tail_fourgram_unique_ratio": round(tail_uniq4, 4),
      "max_nonspace_char_run": max_nonspace_char_run,
      "max_consecutive_identical_lines": max_rep_lines,
      "repetition_fail": repetition_fail,
      "thought_chars": len(thought),
      "answer_chars": len(answer),
  }

  if item["category"] == "ja":
    ratio = cjk_ratio(answer)
    res["cjk_ratio"] = round(ratio, 4)
    res["cjk_pass"] = ratio >= 0.30

  if item["category"] == "code" and "tests" in item:
    res["code_check"] = check_code_prompt(answer, item["tests"])

  if item["category"] == "math" and "expected_answer" in item:
    exp = str(item["expected_answer"])
    res["math_contains_expected"] = bool(re.search(rf"(?<!\d){re.escape(exp)}(?!\d)", answer))

  if gen_token_ids is not None and hf_token_ids is not None:
    first_div = None
    for idx, (a, b) in enumerate(zip(hf_token_ids, gen_token_ids)):
      if a != b:
        first_div = idx
        break
    if first_div is None and len(hf_token_ids) != len(gen_token_ids):
      first_div = min(len(hf_token_ids), len(gen_token_ids))
    n64 = min(64, len(hf_token_ids), len(gen_token_ids))
    exact64 = (
        sum(1 for a, b in zip(hf_token_ids[:n64], gen_token_ids[:n64]) if a == b) / n64
        if n64 > 0
        else 0.0
    )
    res["first_divergence_pos"] = first_div
    res["first64_token_match_rate"] = round(exact64, 4)

  return res
