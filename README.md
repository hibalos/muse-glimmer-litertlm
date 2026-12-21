# Muse Glimmer 1.5 30B → LiteRT-LM (`.litertlm`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hibalos/muse-glimmer-litertlm/blob/main/notebooks/colab.ipynb)

Custom `litert-torch` `ModelExtension`, numerical parity tests, reproducible conversion scripts, quality/fidelity evaluations, and multi-hardware benchmarks for converting **`meta-models/Muse-Glimmer-1.5-30B`** (text decoder, Apache-2.0) to **LiteRT-LM (`.litertlm`)** and comparing it head-to-head against **`llama.cpp`** (official `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`) and **Hugging Face BF16**.

> **Full measured results, failure logs, passkey long-context isolation, and pros/cons are documented in [`REPORT.md`](REPORT.md).**

## Key Results at a Glance

- **Full 52-layer 30B INT4 Conversion (`dynamic_wi4b32_afp32`, `cache=8192`)**: **Succeeded** via Converter V2 (`use_v2=True`) on Linux x86_64 (32 vCPU, 256 GiB RAM) in **3h 16m 09s**, Peak RSS **106.32 GiB**. Final bundle size: **14.62 GiB (`15,696,494,592` bytes)** — within 9.75 MiB (0.065%) of the official `Q4_K` GGUF (`14.61 GiB`).
- **Windows 11 + NVIDIA GeForce RTX 5070 Ti (16 GB VRAM)**:
  - **LiteRT-LM `--backend gpu` (WebGPU / ML Drift)** fits inside 16 GB dedicated VRAM (**15,713 MiB** peak / 16,303 MiB) at full `cache=8192`, achieving **30.68–33.92 tok/s decode** (post-prefill) and **259–455 tok/s prefill** (Warm Init **11.56s** vs Cold Init **96.79s**, 8.37× cache speedup).
  - Head-to-head on the same GPU: `llama.cpp` CUDA (`-ngl 999 -fa 1`) reaches **49.87 tok/s** standalone zero-context decode (`n_prompt=0, n_gen=256`) and **1,990–2,346 tok/s** median prefill (`15,020 MiB` peak VRAM) — LiteRT post-prefill (`p=128`) WebGPU decode reaches **68.0%** of `llama.cpp`'s zero-context CUDA decode, while Prefill is roughly **1/5–1/8**.
- **Quality & Long-Context Findings**:
  - Teacher-forced PPL on exact token IDs (JA 438 / EN 282 / Code 549 tok): LiteRT-LM PTQ INT4 GPU (**5.95 / 9.51 / 1.30**) closely matches HF BF16 (**5.55 / 8.91 / 1.30**) and matches/edges official QAD `Q4_K` (**5.87 / 9.73 / 1.32**).
  - 21-prompt greedy generation: **0/21** garbled, **0/21** repetition failures, **6/6** Python AST + unit-test asserts, **3/3** math accuracy.
  - **Long-context Passkey (`1k / 4k / 7k`, `max_output_tokens=160`)**: LiteRT GPU achieves **16/18** strict post-`<|eom|>` final-answer accuracy up to `4k` (**9/9** at `1k`, **3/3** at `4k Start` distance `3,571 > sliding_window=2048` confirming the 13 NoPE layers, **3/3** at `4k Middle`, and **1/3** strict / **3/3** raw-key recall at `4k End` where 2 trials hit the 160-token cap mid-reasoning), then collapses (`to to to...`) on **0/9** trials at `7k` under default GPU FP16 activations. In a 48-token diagnostic at `6,878` tokens, switching to **`ActivationDataType.FLOAT32` on GPU** (~14.8× slower) or running on **CPU** eliminated the collapse and accurately quoted the passkey in reasoning (whereas disabling `ringbuffers_local_attention` reproduced the collapse).
- **Known Runtime Failures (Documented & Reproducible)**:
  - **TensorRT-RTX (`--backend npu`)**: Deterministic native crash (`SIGSEGV` / `0xC0000005` in `cuLaunchKernel` / `nvcuda64.dll`) across all three tested NVIDIA GPUs (Colab L4 22.5 GiB Ada, Windows RTX 5070 Ti 16 GB Blackwell, and Linux RTX PRO 6000 96 GB Blackwell at 15.50 GiB / 96 GiB VRAM).
  - **Headless Linux GPU (`--backend gpu`)**: Fails with `VK_ERROR_INCOMPATIBLE_DRIVER` / `No adapters found` in containers lacking an NVIDIA Vulkan ICD (Google Colab L4 and headless Linux RTX PRO 6000).
  - **Apple Silicon Mac (16 GB Unified Memory)**: Metal warmup (`--max-num-tokens 512 --cache no`) triggered a `+8.15 GiB` swap surge within 52s (safely aborted); CPU timed out at 120s (`0.56 GiB` RSS) amid YNNPACK `allow_blockwise` fallback logs.

## Repository Layout

- [`src/muse_glimmer_extension.py`](src/muse_glimmer_extension.py) — `litert-torch` `ModelExtension` for `muse_glimmer` / `muse_glimmer_text`
- [`tests/test_tiny.py`](tests/test_tiny.py) — Phase 1 tiny-model parity, norm edge cases, NoPE sensitivity, sliding-window boundary, and subgraph `rank <= 4` checks
- [`scripts/`](scripts/) — Reproducible conversion (`02b_convert_30b.sh`), HF reference (`03_hf_bf16_reference.py`), LiteRT-LM eval (`03_eval_litertlm.py`, `03b_litert_logits.py`, `03c_passkey_eval.py`), benchmarking (`04_bench_litertlm.py`), and `llama.cpp` comparison (`05_llamacpp_colab_l4.py`, `05b_llamacpp_eval_and_bench.py`)
- [`eval/`](eval/) — Pre-committed evaluation prompts (`prompts.jsonl`), scoring passages (`scoring_passages.json`), and thresholds (`thresholds.json`)
- [`requirements/`](requirements/) — Pinned toolchains split by role (`convert.txt`, `reference.txt`, `runtime.txt`)
- [`results/`](results/) — Measured JSON outputs (`phase1/`, `phase2/`, `phase3/`, `phase4/`, `llamacpp_colab_l4.json`)
- [`notebooks/colab.ipynb`](notebooks/colab.ipynb) — Thin Google Colab runner notebook (Phase 1 tiny tests + Colab L4 `llama.cpp` benchmark + runtime smoke test)
- [`REPORT.md`](REPORT.md) — Complete technical report (measured data only)

## Quick Reproduction

### 1. Phase 1 Tiny Verification (Runs on Google Colab L4 or any Linux x86_64)

```bash
uv venv --python 3.11 .venv_convert
uv pip install --python .venv_convert/bin/python -r requirements/convert.txt
.venv_convert/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('meta-models/Muse-Glimmer-1.5-30B', local_dir='./muse_meta', allow_patterns=['config.json', 'generation_config.json', 'processor_config.json', 'model.safetensors.index.json', 'tokenizer*', 'chat_template*', '*.jinja'])"
.venv_convert/bin/python tests/test_tiny.py ./muse_meta ./phase1_out
```

### 2. Full 52-Layer 30B INT4 Conversion (Requires Linux x86_64, >= 192 GiB RAM, >= 400 GB Free SSD)

```bash
bash scripts/02b_convert_30b.sh /path/to/Muse-Glimmer-1.5-30B ./out/int4_c8192 dynamic_wi4b32_afp32 8192
```

### 3. Run & Benchmark `.litertlm`

```bash
uv venv --python 3.11 .venv_rt
uv pip install --python .venv_rt/bin/python -r requirements/runtime.txt
.venv_rt/bin/litert-lm describe ./out/int4_c8192/model.litertlm
.venv_rt/bin/litert-lm benchmark ./out/int4_c8192/model.litertlm --backend gpu -p 1024 -d 256 --runs 3 --max-num-tokens 8192
```

## Note on Weights & Privacy

Model weights (`.safetensors`, `.gguf`, `.tflite`, `.litertlm`) and runtime compilation caches are excluded via `.gitignore` and are not redistributed in this repository. Download the original weights directly from [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) and [`meta-models/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF).

## License

Apache-2.0 (see [`LICENSE`](LICENSE)).
