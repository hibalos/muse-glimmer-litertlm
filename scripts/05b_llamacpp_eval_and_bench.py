#!/usr/bin/env python3
"""Evaluate and benchmark official Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf with llama.cpp:
1. Speed benchmark via `llama-bench` (`-p 128,1024,4096`, `-n 256`, `-pg 128,256 / 1024,256 / 4096,256`, CPU-only).
2. Full-vocabulary first-token logits on all 24 prompts via `libllama.so` (`llama_get_logits_ith`)
   compared directly against `hf_bf16_logits.npz` (exact KL, Pearson r, top-1, top-5, NaN/Inf).
3. Teacher-forced PPL on JA / EN / Code passages via `libllama.so` (exact same token IDs as HF BF16).
4. Greedy generation on all 21 prompts (max 1024 tokens, EOS=[200001, 200008]) via `llama-server`
   using exact pre-rendered token IDs (`rendered_eval.json`), graded with `03_eval_metrics.py`.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import math
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
spec = importlib.util.spec_from_file_location(
    "eval_metrics", str(Path(__file__).resolve().parent / "03_eval_metrics.py")
)
em = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(em)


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


def http_post_json(url: str, payload: dict, timeout: int = 300) -> dict:
  req = urllib.request.Request(
      url,
      data=json.dumps(payload).encode("utf-8"),
      headers={"Content-Type": "application/json"},
      method="POST",
  )
  with urllib.request.urlopen(req, timeout=timeout) as resp:
    return json.loads(resp.read().decode("utf-8"))


def run_server_eval(
    server_bin: str,
    gguf_path: str,
    rendered: dict,
    hf_gen_map: dict,
    out_dir: str,
    n_ctx: int = 8192,
) -> dict:
  port = 18089
  cmd = [
      server_bin,
      "-m",
      gguf_path,
      "-ngl",
      "999",
      "-fa",
      "on",
      "-c",
      str(n_ctx),
      "--port",
      str(port),
      "--host",
      "127.0.0.1",
      "-np",
      "1",
      "--special",
  ]
  print(f"\n$ {' '.join(cmd)}", flush=True)
  srv = subprocess.Popen(
      cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
  )
  try:
    # Wait for /health
    t0 = time.time()
    ready = False
    while time.time() - t0 < 180:
      try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
          if r.status == 200:
            ready = True
            break
      except Exception:
        time.sleep(1.0)
    if not ready:
      raise RuntimeError("llama-server failed to become healthy within 180s")
    print(f"llama-server healthy in {time.time()-t0:.1f}s", flush=True)

    # 1. Greedy generation on all 21 prompts using exact token_ids!
    print("\n=== llama.cpp greedy generation (21 prompts, exact token IDs) ===", flush=True)
    gen_outputs = []
    gen_metrics = []
    timings_list = []
    for idx, item in enumerate(rendered["gen"], 1):
      t_g = time.time()
      resp = http_post_json(
          f"http://127.0.0.1:{port}/completion",
          {
              "prompt": item["token_ids"],
              "n_predict": 1024,
              "temperature": 0.0,
              "top_k": 1,
              "seed": 42,
              "cache_prompt": False,
              "return_tokens": True,
          },
      )
      raw_text = resp.get("content", "")
      gen_ids = resp.get("tokens")
      stop_type = resp.get("stop_type")
      stopped = bool(
          resp.get("stopped_eos")
          or resp.get("stopped_word")
          or stop_type in ("eos", "word")
      )
      timings = resp.get("timings", {})
      timings_list.append(timings)
      hf_ids = hf_gen_map.get(item["id"], {}).get("gen_token_ids")
      m = em.evaluate_generation(
          item,
          raw_text,
          stopped_cleanly=stopped,
          gen_token_ids=gen_ids,
          hf_token_ids=hf_ids,
      )
      m["gen_tokens"] = len(gen_ids) if gen_ids is not None else timings.get("predicted_n")
      m["prompt_ms"] = timings.get("prompt_ms")
      m["predicted_per_second"] = timings.get("predicted_per_second")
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
          f"  [{idx:02d}/21] {item['id']}: gen={m['gen_tokens']} stop={stopped} "
          f"rep={m['repetition_fail']} match64={m.get('first64_token_match_rate')} "
          f"extra={m.get('code_check') or m.get('cjk_ratio') or m.get('math_contains_expected')}",
          flush=True,
      )

    # 2. Teacher-forced PPL via /completion `n_predict=0, n_probs=1, post_sampling_probs=False`?
    # Better: use llama-server `/completion` with `n_predict=0, return_tokens=False` or `prompt_tokens`
    # Actually `llama-perplexity` or `n_probs`! Let's check `/completion` `n_predict=0` with `n_probs=1` on echo=True:
    # Even cleaner: run `llama-perplexity` or compute exact logprobs with `n_predict=0` & `n_probs=1` if supported,
    # and ALSO check `/completion` timings for real TTFT at p=128, 1024, 4096!
    print("\n=== llama.cpp server real prompt_ms (TTFT proxy) at 128/1024/4096 ===", flush=True)
    real_ttft = {}
    base_tok = rendered["passages"]["en"]["full_ids"]
    for plen in [128, 1024, 4096]:
      seq = [200000] + (base_tok * ((plen // len(base_tok)) + 2))[: plen - 1]
      samples_ms = []
      samples_dec_tps = []
      for _ in range(3):
        r = http_post_json(
            f"http://127.0.0.1:{port}/completion",
            {
                "prompt": seq,
                "n_predict": 32,
                "temperature": 0.0,
                "top_k": 1,
                "cache_prompt": False,
            },
        )
        tm = r.get("timings", {})
        samples_ms.append(tm.get("prompt_ms"))
        samples_dec_tps.append(tm.get("predicted_per_second"))
      real_ttft[str(plen)] = {
          "prompt_ms_samples": samples_ms,
          "decode_tps_samples": samples_dec_tps,
      }
      print(f"  p={plen}: prompt_ms={samples_ms}, dec_tps={samples_dec_tps}", flush=True)

    with open(os.path.join(out_dir, "llamacpp_q4k_generations.jsonl"), "w", encoding="utf-8") as f:
      for row in gen_outputs:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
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
            "mean_first64_match": round(
                float(
                    np.mean([
                        m["first64_token_match_rate"]
                        for m in gen_metrics
                        if "first64_token_match_rate" in m
                    ])
                ),
                4,
            ),
            "per_prompt": gen_metrics,
        },
        "server_ttft_probe": real_ttft,
    }
  finally:
    srv.terminate()
    try:
      srv.wait(timeout=10)
    except Exception:
      srv.kill()


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--gguf", default=None)
  ap.add_argument("--hf-gguf-repo", default="meta-models/Muse-Glimmer-1.5-30B-GGUF")
  ap.add_argument("--hf-gguf-file", default="Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
  ap.add_argument("--rendered-eval", required=True)
  ap.add_argument("--hf-generations", required=True)
  ap.add_argument("--hf-logits-npz", default=None)
  ap.add_argument("--out-dir", required=True)
  ap.add_argument("--llama-dir", default="/tmp/llama.cpp")
  ap.add_argument("--cuda-arch", default="120")
  ap.add_argument("--skip-build", action="store_true")
  args = ap.parse_args()

  os.makedirs(args.out_dir, exist_ok=True)
  # Obtain GGUF locally in /tmp if --gguf is omitted
  local_gguf = args.gguf or "/tmp/model.gguf"
  if not args.gguf:
    local_gguf = "/tmp/model.gguf"
    if not os.path.exists(local_gguf):
      t0 = time.time()
      os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
      try:
        from huggingface_hub import hf_hub_download
      except ImportError:
        stream("pip install -q huggingface_hub hf_xet")
        from huggingface_hub import hf_hub_download
      dl_path = hf_hub_download(
          repo_id=args.hf_gguf_repo,
          filename=args.hf_gguf_file,
          local_dir="/tmp/hf_gguf",
      )
      os.symlink(dl_path, local_gguf) if not os.path.exists(local_gguf) else None
      print(f"Downloaded GGUF {local_gguf} in {time.time()-t0:.1f}s", flush=True)

  bin_dir = os.path.join(args.llama_dir, "build/bin")
  if not args.skip_build and not os.path.exists(os.path.join(bin_dir, "llama-bench")):
    stream(
        "CUDA_VER=$(nvcc --version | sed -n 's/.*release \\([0-9]*\\)\\.\\([0-9]*\\).*/\\1-\\2/p' | head -n 1); "
        "apt-get update -qq && apt-get install -y -qq cmake ninja-build git build-essential libssl-dev "
        "cuda-nvml-dev-${CUDA_VER:-13-2} || true"
    )
    stream(
        "if [ ! -f /usr/local/cuda/targets/x86_64-linux/include/nvml.h ]; then "
        "NVML_H=$(find /usr/local/cuda* /usr/include -name nvml.h 2>/dev/null | head -n 1); "
        "[ -n \"$NVML_H\" ] && ln -sf \"$NVML_H\" /usr/local/cuda/targets/x86_64-linux/include/nvml.h; "
        "fi; ls -la /usr/local/cuda/targets/x86_64-linux/include/nvml.h || true",
        check=False,
    )
    if not os.path.exists(args.llama_dir):
      stream(f"git clone https://github.com/ggml-org/llama.cpp {args.llama_dir}")
      stream(f"git -C {args.llama_dir} checkout 6a72ead8115d17ffe8d37bd32d49cd1135548f96")
    stream(
        f"cmake -S {args.llama_dir} -B {args.llama_dir}/build -G Ninja "
        f"-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES={args.cuda_arch} "
        "-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF"
    )
    stream(
        f"cmake --build {args.llama_dir}/build "
        "--target llama-bench llama-server llama-perplexity -j $(nproc)"
    )

  _, commit_out = stream(f"git -C {args.llama_dir} rev-parse HEAD", check=False)
  llama_commit = commit_out.strip().splitlines()[-1] if commit_out.strip() else "unknown"

  # 1. llama-bench
  bench_bin = os.path.join(bin_dir, "llama-bench")
  mon = VramMonitor()
  mon.start()
  _, out_std = stream(
      f"{bench_bin} -m {local_gguf} -ngl 999 -fa 1 -p 128,1024,4096 -n 256 -r 3 -o json"
  )
  vram_std = mon.stop()
  bench_std = json.loads(out_std[out_std.find("[") : out_std.rfind("]") + 1])

  mon2 = VramMonitor()
  mon2.start()
  _, out_pg = stream(
      f"{bench_bin} -m {local_gguf} -ngl 999 -fa 1 -p 0 -n 0 "
      "-pg 128,256 -pg 1024,256 -pg 4096,256 -r 3 -o json"
  )
  vram_pg = mon2.stop()
  bench_pg = json.loads(out_pg[out_pg.find("[") : out_pg.rfind("]") + 1])

  # 2. Server eval (21 greedy generations + real prompt_ms)
  rendered = json.load(open(args.rendered_eval, encoding="utf-8"))
  hf_gen_map = {}
  for line in open(args.hf_generations, encoding="utf-8"):
    if line.strip():
      r = json.loads(line)
      hf_gen_map[r["id"]] = r

  eval_res = run_server_eval(
      os.path.join(bin_dir, "llama-server"),
      local_gguf,
      rendered,
      hf_gen_map,
      args.out_dir,
  )

  # 2b. Full-vocabulary 24-prompt logits + exact teacher-forced PPL via libllama.so
  logits_summary = None
  exact_ppl_summary = None
  if args.hf_logits_npz and os.path.exists(args.hf_logits_npz):
    print("\n=== llama.cpp full-vocabulary logits + exact token-ID PPL (libllama.so) ===", flush=True)
    cpp_src = r"""
#include "llama.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static float log_softmax_at(const float* logits, int32_t n_vocab, int32_t target) {
    float max_v = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_v) max_v = logits[i];
    }
    double sum_exp = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        sum_exp += std::exp((double)(logits[i] - max_v));
    }
    return (float)((double)(logits[target] - max_v) - std::log(sum_exp));
}

int main(int argc, char** argv) {
    if (argc < 6) return 1;
    const char* model_path = argv[1];
    const char* prompts_txt = argv[2];
    const char* out_bin = argv[3];
    const char* ppl_txt = argv[4];
    const char* ppl_out = argv[5];

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    llama_model* model = llama_model_load_from_file(model_path, mparams);
    if (!model) { fprintf(stderr, "Failed to load model\n"); return 2; }

    const llama_vocab* vocab = llama_model_get_vocab(model);
    int32_t n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 4096;
    cparams.n_batch = 2048;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context* ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "Failed to init ctx\n"); return 3; }

    {
        std::ifstream in(prompts_txt);
        std::ofstream out(out_bin, std::ios::binary);
        std::string line;
        int count = 0;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            std::istringstream iss(line);
            std::vector<llama_token> toks;
            int32_t t;
            while (iss >> t) toks.push_back((llama_token)t);
            llama_memory_clear(llama_get_memory(ctx), true);
            llama_batch batch = llama_batch_get_one(toks.data(), (int32_t)toks.size());
            if (llama_decode(ctx, batch) != 0) {
                fprintf(stderr, "llama_decode failed on prompt %d\n", count);
                return 4;
            }
            const float* logits = llama_get_logits_ith(ctx, -1);
            out.write(reinterpret_cast<const char*>(logits), (size_t)n_vocab * sizeof(float));
            count++;
        }
        fprintf(stderr, "Dumped %d prompts x %d vocab logits\n", count, n_vocab);
    }

    // Exact teacher-forced NLL on exact token IDs (format: name prefix_len tok0 tok1 ...)
    {
        std::ifstream pin(ppl_txt);
        std::ofstream pout(ppl_out);
        std::string line;
        while (std::getline(pin, line)) {
            if (line.empty()) continue;
            std::istringstream iss(line);
            std::string name;
            int32_t prefix_len = 0;
            iss >> name >> prefix_len;
            std::vector<llama_token> toks;
            int32_t t;
            while (iss >> t) toks.push_back((llama_token)t);
            llama_memory_clear(llama_get_memory(ctx), true);
            // Request logits for ALL positions
            llama_batch batch = llama_batch_init((int32_t)toks.size(), 0, 1);
            batch.n_tokens = (int32_t)toks.size();
            for (int32_t i = 0; i < (int32_t)toks.size(); ++i) {
                batch.token[i] = toks[i];
                batch.pos[i] = i;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = 1;
            }
            if (llama_decode(ctx, batch) != 0) {
                fprintf(stderr, "llama_decode failed on ppl %s\n", name.c_str());
                llama_batch_free(batch);
                return 5;
            }
            double sum_nll_all = 0.0;
            int32_t cnt_all = 0;
            double sum_nll_tgt = 0.0;
            int32_t cnt_tgt = 0;
            for (int32_t i = 0; i + 1 < (int32_t)toks.size(); ++i) {
                const float* lg = llama_get_logits_ith(ctx, i);
                float lp = log_softmax_at(lg, n_vocab, toks[i + 1]);
                sum_nll_all += -(double)lp;
                cnt_all++;
                if (i + 1 >= prefix_len) {
                    sum_nll_tgt += -(double)lp;
                    cnt_tgt++;
                }
            }
            llama_batch_free(batch);
            pout << name << " " << cnt_all << " " << (sum_nll_all / cnt_all) << " "
                 << std::exp(sum_nll_all / cnt_all) << " "
                 << cnt_tgt << " " << (sum_nll_tgt / cnt_tgt) << " "
                 << std::exp(sum_nll_tgt / cnt_tgt) << "\n";
        }
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
"""
    cpp_path = "/tmp/dump_logits.cpp"
    bin_path = "/tmp/dump_logits"
    with open(cpp_path, "w") as f:
      f.write(cpp_src)
    inc1 = os.path.join(args.llama_dir, "include")
    inc2 = os.path.join(args.llama_dir, "ggml/include")
    rc_c, _ = stream(
        f"g++ -O2 -std=c++17 {cpp_path} -I{inc1} -I{inc2} "
        f"-L{bin_dir} -Wl,-rpath,{bin_dir} -lllama -lggml -o {bin_path}",
        check=False,
    )
    if rc_c == 0:
      ptxt = "/tmp/logits_prompts.txt"
      with open(ptxt, "w") as f:
        for item in rendered["logits"]:
          f.write(" ".join(str(x) for x in item["token_ids"]) + "\n")
      ppl_txt = "/tmp/ppl_passages.txt"
      with open(ppl_txt, "w") as f:
        for dom, d in rendered["passages"].items():
          f.write(
              f"{dom}_bos {len(d['prefix_ids']) + 1} "
              + " ".join(str(x) for x in [200000] + d["full_ids"])
              + "\n"
          )
          f.write(
              f"{dom}_nobos {len(d['prefix_ids'])} "
              + " ".join(str(x) for x in d["full_ids"])
              + "\n"
          )
      out_bin = "/tmp/llama_logits.bin"
      ppl_out = "/tmp/llama_ppl.txt"
      rc_r, _ = stream(f"{bin_path} {local_gguf} {ptxt} {out_bin} {ppl_txt} {ppl_out}", check=False)
      if rc_r == 0 and os.path.exists(out_bin):
        hf_npz = np.load(args.hf_logits_npz)
        ref_sdpa = hf_npz["sdpa"].astype(np.float32)
        n_p, n_v = ref_sdpa.shape
        cand = np.fromfile(out_bin, dtype=np.float32).reshape(n_p, n_v)
        rows = []
        for idx_p, item in enumerate(rendered["logits"]):
          m = em.compare_logits_pair(ref_sdpa[idx_p], cand[idx_p])
          m["id"] = item["id"]
          rows.append(m)
        logits_summary = {
            "n_prompts": len(rows),
            "top1_match_rate": sum(r["top1_match"] for r in rows) / len(rows),
            "top5_overlap_mean": float(np.mean([r["top5_overlap"] for r in rows])),
            "kl_mean": float(np.mean([r["kl_ref_cand"] for r in rows])),
            "pearson_mean": float(np.mean([r["pearson_r"] for r in rows])),
            "nan_inf_total": sum(r["nan_inf"] for r in rows),
            "per_prompt": rows,
        }
        print(
            "llama.cpp Q4_K vs HF BF16 logits:",
            {k: v for k, v in logits_summary.items() if k != "per_prompt"},
            flush=True,
        )
      if os.path.exists(ppl_out):
        exact_ppl_summary = {}
        for line in open(ppl_out):
          parts = line.strip().split()
          if len(parts) == 7:
            exact_ppl_summary[parts[0]] = {
                "all_tokens": int(parts[1]),
                "all_nll": round(float(parts[2]), 6),
                "all_ppl": round(float(parts[3]), 4),
                "target_tokens": int(parts[4]),
                "target_nll": round(float(parts[5]), 6),
                "target_ppl": round(float(parts[6]), 4),
            }
        print("llama.cpp Q4_K exact token-ID PPL:", exact_ppl_summary, flush=True)

  # 3. Teacher-forced PPL via llama-perplexity on the 3 passages (secondary reference)
  ppl_bin = os.path.join(bin_dir, "llama-perplexity")
  ppl_res = {}
  for dom, d in rendered["passages"].items():
    pfile = f"/tmp/passage_{dom}.txt"
    with open(pfile, "w", encoding="utf-8") as f:
      f.write(d["prefix"] + d["target"])
    _, pout = stream(
        f"{ppl_bin} -m {local_gguf} -ngl 999 -fa on -c 2048 -f {pfile}",
        check=False,
    )
    ppl_res[dom] = pout[-600:]

  gpu_name = subprocess.run(
      "nvidia-smi --query-gpu=name --format=csv,noheader",
      shell=True,
      text=True,
      capture_output=True,
  ).stdout.strip()

  summary = {
      "hardware": gpu_name,
      "llama_cpp_commit": llama_commit,
      "model_file": os.path.basename(local_gguf),
      "model_size_bytes": os.path.getsize(os.path.realpath(local_gguf)),
      "vram_standalone": vram_std,
      "vram_pg": vram_pg,
      "benchmarks": {
          "standalone_pp_tg": bench_std,
          "prompt_then_gen_pg": bench_pg,
      },
      "eval": eval_res,
      "logits_vs_hf_bf16": logits_summary,
      "exact_token_id_ppl": exact_ppl_summary,
      "perplexity_raw": ppl_res,
  }
  out_json = os.path.join(args.out_dir, "llamacpp_rtx_pro_6000_summary.json")
  with open(out_json, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
  print(f"\n=== SAVED {out_json} ===", flush=True)


if __name__ == "__main__":
  main()
