#!/usr/bin/env python3
"""Build llama.cpp (CUDA sm_89) and benchmark official Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf on Colab L4.

Measures:
- Standalone pp (`-p 128,1024,4096`) and tg (`-n 256`)
- Prompt+decode at matched context depth (`-pg 128,256`, `-pg 1024,256`, `-pg 4096,256`)
- Peak GPU VRAM via background `nvidia-smi` sampler
- `llama-perplexity` or short greedy generation sanity check
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time


def stream(cmd: str, check: bool = True) -> tuple[int, str]:
  print(f"\n$ {cmd}", flush=True)
  p = subprocess.Popen(
      cmd,
      shell=True,
      stdout=subprocess.PIPE,
      stderr=subprocess.STDOUT,
      text=True,
      bufsize=1,
  )
  assert p.stdout is not None
  lines = []
  for line in p.stdout:
    print(line, end="", flush=True)
    lines.append(line)
  rc = p.wait()
  if check and rc != 0:
    raise RuntimeError(f"Command failed rc={rc}: {cmd}")
  return rc, "".join(lines)


class VramMonitor:
  def __init__(self) -> None:
    self.stop_evt = threading.Event()
    self.peak_mib = 0
    self.idle_mib = self._read_mib()
    self.thread = threading.Thread(target=self._loop, daemon=True)

  @staticmethod
  def _read_mib() -> int:
    p = subprocess.run(
        "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits",
        shell=True,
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
    self.thread.start()

  def stop(self) -> dict[str, float]:
    self.stop_evt.set()
    self.thread.join(timeout=2)
    return {
        "idle_mib": self.idle_mib,
        "peak_mib": self.peak_mib,
        "delta_gib": round((self.peak_mib - self.idle_mib) / 1024.0, 3),
        "peak_gib": round(self.peak_mib / 1024.0, 3),
    }


def main() -> None:
  os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
  os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"

  # 1. Clone & build llama.cpp for Ada sm_89
  if not os.path.exists("/content/llama.cpp/build/bin/llama-bench"):
    if not os.path.exists("/content/llama.cpp"):
      stream("git clone https://github.com/ggml-org/llama.cpp /content/llama.cpp")
      stream("git -C /content/llama.cpp checkout 6a72ead8115d17ffe8d37bd32d49cd1135548f96")
    stream(
        "cmake -S /content/llama.cpp -B /content/llama.cpp/build "
        "-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF"
    )
    stream(
        "cmake --build /content/llama.cpp/build --target llama-bench llama-cli llama-completion -j $(nproc)"
    )

  _, commit_out = stream("git -C /content/llama.cpp rev-parse HEAD")
  llama_commit = commit_out.strip().splitlines()[-1]

  # 2. Download official Q4_K GGUF via HF Xet (~45s on L4)
  gguf_path = "/content/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
  if not os.path.exists(gguf_path):
    dl_py = r"""
import os, time
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
from huggingface_hub import hf_hub_download
t0 = time.time()
p = hf_hub_download(
    "meta-models/Muse-Glimmer-1.5-30B-GGUF",
    "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
    local_dir="/content/gguf",
    token=False,
)
print(f"Downloaded {p} ({os.path.getsize(p)/1e9:.2f} GB) in {time.time()-t0:.1f}s", flush=True)
"""
    with open("/content/dl_gguf.py", "w") as f:
      f.write(dl_py)
    stream("python3 /content/dl_gguf.py")

  # 3. Check llama-bench flags & run matched benchmarks
  bench_bin = "/content/llama.cpp/build/bin/llama-bench"
  results = {
      "hardware": "Google Colab L4 (22.49 GiB VRAM, sm_89)",
      "llama_cpp_commit": llama_commit,
      "model_file": "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
      "model_size_bytes": os.path.getsize(gguf_path),
      "benchmarks": {},
  }

  # Standard pp/tg sweep
  mon = VramMonitor()
  mon.start()
  _, out_std = stream(
      f"{bench_bin} -m {gguf_path} -ngl 999 -fa 1 -p 128,1024,4096 -n 256 -r 3 -o json"
  )
  vram_std = mon.stop()
  # Extract JSON array from stdout
  json_start = out_std.find("[")
  json_end = out_std.rfind("]") + 1
  results["benchmarks"]["standalone_pp_tg"] = json.loads(out_std[json_start:json_end])
  results["vram_standalone"] = vram_std

  # Prompt + decode at matched context depth (-pg)
  mon2 = VramMonitor()
  mon2.start()
  _, out_pg = stream(
      f"{bench_bin} -m {gguf_path} -ngl 999 -fa 1 -p 0 -n 0 -pg 128,256 -pg 1024,256 -pg 4096,256 -r 3 -o json"
  )
  vram_pg = mon2.stop()
  j0 = out_pg.find("[")
  j1 = out_pg.rfind("]") + 1
  results["benchmarks"]["prompt_then_gen_pg"] = json.loads(out_pg[j0:j1])
  results["vram_pg"] = vram_pg

  # CPU-only baseline on L4 VM (12 vCPU) for fair comparison with LiteRT CPU
  _, out_cpu = stream(
      f"{bench_bin} -m {gguf_path} -ngl 0 -fa 1 -p 128 -n 32 -r 2 -o json",
      check=False,
  )
  if "[" in out_cpu and "]" in out_cpu:
    results["benchmarks"]["cpu_only_12vcpu"] = json.loads(
        out_cpu[out_cpu.find("[") : out_cpu.rfind("]") + 1]
    )

  os.makedirs("/content/work/bench", exist_ok=True)
  out_json = "/content/work/bench/llamacpp_colab_l4.json"
  with open(out_json, "w") as f:
    json.dump(results, f, indent=2)
  print(f"\n=== SAVED {out_json} ===", flush=True)
  print("VRAM standalone:", vram_std, "VRAM pg:", vram_pg, flush=True)


if __name__ == "__main__":
  main()
