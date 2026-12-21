#!/usr/bin/env python3
"""Standardized LiteRT-LM benchmark runner across CPU / GPU / NPU (TensorRT-RTX).

Runs `litert-lm describe` and `litert-lm benchmark` for specified backends and
prompt/decode matrix, capturing:
- Prefill tokens/s, Decode tokens/s, Init time, TTFT, Init-to-first-token
- Peak process RSS (via `/usr/bin/time -v` on Linux or Python resource/psutil)
- Peak GPU VRAM (via `nvidia-smi` polling if NVIDIA GPU present)
- Cold vs warm run separation (especially for GPU/NPU shader/engine caching)
- Exact stderr/stdout on failure (failures are first-class recorded results)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path


class VramMonitor:
  def __init__(self) -> None:
    self.has_nvidia = shutil.which("nvidia-smi") is not None
    self.stop_evt = threading.Event()
    self.peak_mib = 0
    self.idle_mib = self._read_mib() if self.has_nvidia else 0
    self.thread = threading.Thread(target=self._loop, daemon=True)

  @staticmethod
  def _read_mib() -> int:
    p = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
        capture_output=True,
    )
    try:
      return int(p.stdout.strip().splitlines()[0])
    except Exception:
      return 0

  def _loop(self) -> None:
    while not self.stop_evt.is_set():
      m = self._read_mib()
      if m > self.peak_mib:
        self.peak_mib = m
      time.sleep(0.1)

  def start(self) -> None:
    if self.has_nvidia:
      self.thread.start()

  def stop(self) -> dict[str, float] | None:
    if not self.has_nvidia:
      return None
    self.stop_evt.set()
    self.thread.join(timeout=2)
    return {
        "idle_mib": self.idle_mib,
        "peak_mib": self.peak_mib,
        "delta_gib": round((self.peak_mib - self.idle_mib) / 1024.0, 3),
        "peak_gib": round(self.peak_mib / 1024.0, 3),
    }


def parse_litert_bench_output(text: str) -> dict[str, float | str | None]:
  def _find_float(pattern: str) -> float | None:
    m = re.search(pattern, text)
    return float(m.group(1)) if m else None

  return {
      "prefill_tok_s": _find_float(r"Prefill\s+speed[^0-9]*([0-9]+(?:\.[0-9]+)?)\s*tokens?/s"),
      "decode_tok_s": _find_float(r"Decode\s+speed[^0-9]*([0-9]+(?:\.[0-9]+)?)\s*tokens?/s"),
      "init_sec": _find_float(r"Init\s+time[^0-9]*([0-9]+(?:\.[0-9]+)?)\s*s"),
      "ttft_sec": _find_float(r"Time\s+to\s+first\s+token[^0-9]*([0-9]+(?:\.[0-9]+)?)\s*s"),
      "init_to_first_token_sec": _find_float(
          r"Init\s+to\s+first\s+token[^0-9]*([0-9]+(?:\.[0-9]+)?)\s*s"
      ),
      "peak_rss_kb": _find_float(r"Maximum resident set size \(kbytes\):\s*([0-9]+)"),
  }


def run_cmd(cmd: list[str], timeout_sec: int = 1800) -> dict:
  use_gnu_time = platform.system() == "Linux" and os.path.exists("/usr/bin/time")
  full_cmd = ["/usr/bin/time", "-v"] + cmd if use_gnu_time else cmd
  mon = VramMonitor()
  mon.start()
  t0 = time.time()
  try:
    p = subprocess.run(
        full_cmd,
        text=True,
        capture_output=True,
        timeout=timeout_sec,
    )
    elapsed = round(time.time() - t0, 2)
    vram = mon.stop()
    combined = (p.stdout or "") + "\n" + (p.stderr or "")
    parsed = parse_litert_bench_output(combined)
    fatal_markers = (
        "An error occurred",
        "Traceback (most recent call last)",
        "LiteRtLmError",
        "Failed to initialize",
        "Failed to create compiled model",
        "VK_ERROR_",
        "RuntimeError:",
    )
    has_fatal_output = any(m in combined for m in fatal_markers)
    has_metrics = (
        parsed.get("prefill_tok_s") is not None
        and parsed.get("decode_tok_s") is not None
    )
    success = (p.returncode == 0) and (not has_fatal_output) and has_metrics
    return {
        "cmd": " ".join(cmd),
        "returncode": p.returncode,
        "success": success,
        "elapsed_sec": elapsed,
        "vram": vram,
        "parsed": parsed,
        "output_tail": combined[-3000:],
    }
  except subprocess.TimeoutExpired as exc:
    elapsed = round(time.time() - t0, 2)
    vram = mon.stop()
    out = (exc.stdout or b"").decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
    err = (exc.stderr or b"").decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    return {
        "cmd": " ".join(cmd),
        "returncode": -124,
        "timeout": True,
        "elapsed_sec": elapsed,
        "vram": vram,
        "parsed": {},
        "output_tail": (out + "\n" + err)[-3000:],
    }


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--litert-lm-bin", default="litert-lm")
  ap.add_argument("--model", required=True)
  ap.add_argument("--backends", nargs="+", default=["cpu"])
  ap.add_argument("--prefill-lens", nargs="+", type=int, default=[128, 1024, 4096])
  ap.add_argument("--decode-len", type=int, default=256)
  ap.add_argument("--runs", type=int, default=3)
  ap.add_argument("--max-num-tokens", type=int, default=8192)
  ap.add_argument("--hardware-label", required=True)
  ap.add_argument("--out-json", required=True)
  ap.add_argument("--timeout", type=int, default=1800)
  args = ap.parse_args()

  ver = subprocess.run([args.litert_lm_bin, "--version"], text=True, capture_output=True)
  desc = subprocess.run(
      [args.litert_lm_bin, "describe", args.model],
      text=True,
      capture_output=True,
  )

  results: dict = {
      "hardware_label": args.hardware_label,
      "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
      "litert_lm_version": (ver.stdout + ver.stderr).strip(),
      "model_file": os.path.basename(args.model),
      "model_size_bytes": os.path.getsize(os.path.realpath(args.model)),
      "describe_rc": desc.returncode,
      "describe_output": (desc.stdout + desc.stderr).strip(),
      "benchmarks": {},
  }

  for be in args.backends:
    be_runs = []
    # Cold single-run probe first at p=128 d=16 (or first prefill_len)
    probe_cmd = [
        args.litert_lm_bin,
        "benchmark",
        args.model,
        "--backend",
        be,
        "-p",
        str(args.prefill_lens[0]),
        "-d",
        "16",
        "--runs",
        "1",
        "--max-num-tokens",
        str(args.max_num_tokens),
    ]
    print(f"\n=== [{be}] cold probe: {' '.join(probe_cmd)} ===", flush=True)
    probe_res = run_cmd(probe_cmd, timeout_sec=args.timeout)
    probe_res["label"] = f"cold_p{args.prefill_lens[0]}_d16_r1"
    be_runs.append(probe_res)
    print(
        f"  rc={probe_res['returncode']} elapsed={probe_res['elapsed_sec']}s "
        f"parsed={probe_res['parsed']} vram={probe_res['vram']}",
        flush=True,
    )
    if not probe_res.get("success", False):
      results["benchmarks"][be] = be_runs
      continue

    for plen in args.prefill_lens:
      cmd = [
          args.litert_lm_bin,
          "benchmark",
          args.model,
          "--backend",
          be,
          "-p",
          str(plen),
          "-d",
          str(args.decode_len),
          "--runs",
          str(args.runs),
          "--max-num-tokens",
          str(args.max_num_tokens),
      ]
      print(f"\n=== [{be}] p={plen} d={args.decode_len} r={args.runs} ===", flush=True)
      res = run_cmd(cmd, timeout_sec=args.timeout)
      res["label"] = f"p{plen}_d{args.decode_len}_r{args.runs}"
      be_runs.append(res)
      print(
          f"  rc={res['returncode']} elapsed={res['elapsed_sec']}s "
          f"parsed={res['parsed']} vram={res['vram']}",
          flush=True,
      )
      if not res.get("success", False):
        break
    results["benchmarks"][be] = be_runs

  os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
  with open(args.out_json, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
  print(f"\n=== SAVED {args.out_json} ===", flush=True)


if __name__ == "__main__":
  main()
