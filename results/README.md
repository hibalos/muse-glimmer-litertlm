# Measured Results (`results/`)

All JSON/JSONL files in this directory contain **actual measured outputs** collected from reproducible scripts in `scripts/` and `tests/`. Unmeasured configurations are never estimated or extrapolated.

## Directory Layout

- `phase1/` — Phase 1 tiny-model verification and runtime smoke tests:
  - `phase1_results.json` — `MuseGlimmerExtension` patch parity, norm edge cases, `torch.export`, Converter V2 FP32/INT4 export, `rank <= 4` tensor check, HF eager vs TFLite parity, sliding-window boundary parity, NoPE sensitivity control, externalized embedder parity, and production-ratio GQA=16 export.
  - `composite_inspection.json` — Direct FlatBuffer inspection of `odml.sdpa_transposed` (`is_causal=False` on sliding layers, `is_causal=True` on full layers) and `odml.rms_norm` epsilon attributes.
  - `p1_comp_on_verification.json` — Composite-ON (`apply_gpu_composites=True`) numerical parity against HF eager (`first`, `decode_8`, `split_prefill`, sliding boundary `len=15..33`).
  - `backend_smoke_colab_l4.json` — Google Colab L4 smoke test of `tiny_int4_comp_on` / `tiny_int4_comp_off` across `cpu`, `gpu` (WebGPU/Vulkan error), and `npu` (`rc=139` TensorRT-RTX crash).
- `phase2/` — Full 52-layer 30B conversion metrics:
  - `conversion_30b_int4_c8192.json` — Wall-clock time, peak RSS (`/usr/bin/time -v`), exact artifact byte sizes, SHA-256, and `litert-lm describe` metadata.
- `phase3/` — Quality & fidelity evaluations on the pre-committed `eval/` suite:
  - `hf_bf16_summary.json` & `hf_bf16_aux_diagnostics.json` — Hugging Face BF16 reference (`eager` vs `sdpa` noise floor, teacher-forced PPL on JA/EN/Code, 21-prompt greedy generation, and auxiliary single-char-run diagnostics).
  - `llamacpp_rtx_pro_6000_summary.json`, `llamacpp_q4k_generations.jsonl`, & `llamacpp_rtx_pro_6000_regraded_from_token_ids.json` — Official `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`llama.cpp` CUDA `sm_120a`) speed, VRAM, 24-prompt full-vocab logits vs HF BF16, exact token-ID teacher-forced PPL, raw token-ID generations, and special-token-preserved regrading (`scripts/03d_regrade_generations.py`).
  - `litert_int4_c8192_gpu_summary.json` & `litert_int4_c8192_cpu_summary.json` — Exported 30B INT4 `.litertlm` teacher-forced scoring (`run_text_scoring`) and 21-prompt greedy generation on GPU (WebGPU) and CPU (XNNPACK).
  - `litert_int4_c8192_logits_summary.json` — 24-prompt full-vocab first-token logits vs HF BF16 SDPA on raw quantized TFLite.
  - `passkey_8k_rtx5070ti.json` & `passkey_7k_isolation_rtx5070ti.json` — 1k/4k/7k passkey evaluation (`sliding_window=2048` check) and 7k GPU FP16 vs GPU `FLOAT32` vs CPU vs `ringbuffers=False` isolation diagnostic.
- `llamacpp_colab_l4.json` — Official Q4_K GGUF `llama-bench` baseline on Google Colab L4 (22.49 GiB VRAM).
- `phase4/` — Multi-hardware speed and memory comparison:
  - `litert_int4_cpu_32vcpu_bench.json` — Linux x86_64 (32 vCPU, 256 GiB RAM) LiteRT-LM CPU benchmark.
  - `litert_int4_colab_l4_bench.json` — Google Colab L4 LiteRT-LM `cpu` / `gpu` / `npu` benchmark & error logs.
  - `litert_int4_pro6000_bench.json` & `litert_int4_pro6000_npu_bench.json` — NVIDIA RTX PRO 6000 (96 GB, Linux) LiteRT-LM `cpu` / `gpu` / `npu` (TensorRT-RTX) benchmarks & crash logs.
  - `litert_win_rtx5070ti.json` & `llamacpp_win_rtx5070ti.json` — Windows 11 NVIDIA GeForce RTX 5070 Ti (16 GB VRAM) head-to-head LiteRT-LM (`gpu` / `cpu` / `npu`) and `llama.cpp` (`-ngl` sweep + full `-r 3`) benchmarks.
  - `litert_int4_mac_m4_16gb.json` — Apple Silicon Mac (Apple M4, 16 GB Unified Memory) safe memory-limit test.
