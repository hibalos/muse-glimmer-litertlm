# Muse Glimmer 1.5 30B → LiteRT-LM 変換・実測レポート

## 0. 結論（5 行以内）
- **変換**: **成功**（フル 52 層テキストデコーダ、`dynamic_wi4b32_afp32`・`cache_length=8192`、所要 **196 分 09 秒（3:16:09）**、ピーク RAM **106.32 GiB**、最終 `.litertlm` **14.62 GiB**）。
- **動作**: **Windows 11 + RTX 5070 Ti（16 GB VRAM）の `--backend gpu`（WebGPU / ML Drift）** が専用 VRAM **15.34 GiB（15,713 MiB）** に収まり完走。Linux / Windows / Google Colab L4 の `--backend cpu` も完走。一方、**TensorRT-RTX（`--backend npu`）は 3 GPU・2 OS（96 GB VRAM 含む）すべてでネイティブクラッシュ**、ヘッドレス Linux（Colab L4 含む）の `--backend gpu` は Vulkan ICD 不在で起動不可、Apple M4（16 GB）は Metal warmup 時のスワップ急増（+8.15 GiB）および CPU タイムアウトで実用不可。
- **速度**: 同一 RTX 5070 Ti（16 GB）上で LiteRT-LM `--backend gpu` は **Prefill 後 Decode 30.68–33.92 tok/s / Prefill 259–455 tok/s**（`llama.cpp` 公式 Q4_K CUDA の独立ゼロコンテキスト Decode `49.87 tok/s` 比で `p=128` 後 Decode が **68.0%**、Prefill 中央値 `1,990–2,346 tok/s` 比で **約 1/5〜1/8**）。Warm 起動はキャッシュ再利用で 96.79s → **11.56s（8.37 倍高速化）**。
- **破綻**: 短文（21 件生成・PPL）では **破綻なし**（Teacher-Forced PPL は JA 5.95 / EN 9.51 / Code 1.30 で公式 Q4_K と同等〜優位、コード assert 6/6・算数 3/3・文字化け 0）。長文パスキー（`max_output_tokens=160`）は 4k まで **16/18 厳密正解**（`4k Start` 窓外 `dist=3,571` は **3/3 厳密正解**、`4k End` のみ 2 件が思考途中で 160 tok 上限到達・生テキスト抽出 3/3）だが、**GPU 既定（FP16 活性）では 4.3k〜7k で `to to to...` 反復崩壊が発生**（48 tok 診断で GPU `ActivationDataType.FLOAT32` と CPU が崩壊を解消し思考内でキーを正確に再現）。
- **一言**: 自前 `ModelExtension` により 30B 級ハイブリッド注意（Sliding RoPE + NoPE）モデルを 14.62 GiB の `.litertlm` へ変換し 16 GB GPU の WebGPU で 34 tok/s 動作まで実証できた一方、長文 GPU FP16 安定性と NVIDIA TensorRT-RTX（NPU）のクラッシュが現行 nightly の明確な制約である。

---

## 1. 環境

### 1.1 測定ハードウェア・OS
| 役割 | ハードウェア | OS / ドライバ |
|---|---|---|
| 変換・高 RAM CPU 評価 | Linux x86_64（32 vCPU, 256 GiB RAM, 500 GB SSD） | Ubuntu 24.04 |
| GPU 参照（HF BF16）・大容量 GPU 評価 | NVIDIA RTX PRO 6000 Blackwell（96 GB VRAM, `sm_120`, 20 vCPU, 80 GiB RAM） | Linux x86_64, CUDA 13.2.86 |
| 中容量クラウド GPU 検証 | Google Colab L4（NVIDIA L4 22.49 GiB VRAM `sm_89`, 12 vCPU, 52.9 GiB RAM, 236 GiB SSD） | Ubuntu 24.04, Driver `580.82.07`, CUDA 13.0 |
| ローカル 16 GB GPU 検証 | NVIDIA GeForce RTX 5070 Ti（16,303 MiB VRAM `sm_120`, Ryzen 9 8945HS, 64 GB RAM） | Windows 11 Pro (`Build 26300`), Driver `617.14` |
| 16 GB 統合メモリ限界検証 | Apple Silicon Mac（Apple M4, 16 GB Unified Memory） | macOS `26.5` (`arm64`) |

### 1.2 ツールチェーン・固定バージョン
- **モデルソース**: `meta-models/Muse-Glimmer-1.5-30B`（Apache-2.0, 52 層：Sliding Window=2048 RoPE 39 層 + Full Attention NoPE 13 層、GQA `16Q/1KV` `head_dim=128`、語彙 `202,048`）
- **比較 GGUF**: `meta-models/Muse-Glimmer-1.5-30B-GGUF` / `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`（`15,686,273,440` bytes = `14.61 GiB`、公式 QAD 量子化）
- **変換環境（`requirements/convert.txt`, Python 3.11）**:
  - `litert-torch-nightly==0.12.0.dev20261220`
  - `ai-edge-litert-nightly==2.6.0.dev20261219`
  - `litert-quantizer-nightly==0.14.0.dev20261220`
  - `litert-lm-builder-nightly==0.22.0.dev20261219`
  - `litert-converter==0.8.0.dev20261219`
  - `tf-nightly==2.23.0.dev20261203`（Converter V2 必須）
  - `torch==2.16.0`, `torchao==0.18.0`, `transformers==5.27.1`, `safetensors==0.9.0rc1`, `numpy==2.4.6`
- **実行環境（`requirements/runtime.txt`, Python 3.11）**:
  - `litert-lm-nightly==0.22.0.dev20261219` / `litert-lm-api-nightly==0.22.0.dev20261219`
  - NPU 検証時追加: `ai-edge-litert-sdk-nvidia-nightly==2.6.0.dev20261219`, `tensorrt-rtx-cu12-libs==1.7.1.116`
- **`llama.cpp`**: commit `6a72ead8115d17ffe8d37bd32d49cd1135548f96`（Windows 公式ビルド `b13559` CUDA 13.5、Colab L4 CUDA `sm_89` ビルド、RTX PRO 6000 CUDA `sm_120a` ビルド）

---

## 2. 変換の記録

### 2.1 `MuseGlimmerExtension` の設計・パッチ差分（[`src/muse_glimmer_extension.py`](src/muse_glimmer_extension.py)）
全パラメータ名を変更せず（Converter V2 の safetensors ストリーミング重み解決を維持）、以下 4 点をパッチした：
1. **3 種の RMSNorm の忠実な再現**:
   - `MuseGlimmerTextCenteredRMSNorm`（`input` / `pre_ff` `eps=1e-5`, `post_attn` / `post_ff` `eps=1e-8`）: FP32 で `(1 + weight)` スケーリングし `rms_norm_with_hlfb` へ写像。
   - `MuseGlimmerRMSNorm`（`with_scale=True`、最終 norm）: FP32 で `weight` を直接渡し `rms_norm_with_hlfb` へ写像。
   - `MuseGlimmerRMSNorm`（`with_scale=False`、`embed_norm` / `qk_norm`）: 重みなし eager FP32 RMSNorm を維持。
2. **Sliding / Full 注意属性のブリッジ**: `transformers==5.27.1` の `MuseGlimmerTextAttention` は `is_local_attention` を持つが、`litert-torch` 側は `is_sliding` / `layer_type` を参照する。`patch_model` 内で例外安全な `try/finally` で両属性をブリッジし、GPU SDPA コンポジット（`odml.sdpa_transposed`）が Sliding 層を `is_causal=False`、Full（NoPE）層を `is_causal=True` として正しく出力するようにした。
3. **HF Attention forward の温存**: `qk_scale_factor=3.87`（Q 側のみ）、NoPE 層（`layer_rope_theta==0`）、全幅 sigmoid `gate_proj`、および出力側の `output_multiplier` + `final_logit_softcapping=20.0` をそのまま維持。
4. **テキストデコーダ分離**: `update_export_config` で `externalize_embedder=True, export_vision_encoder=False` を強制し、マルチモーダル分岐の boolean インデックス代入を回避。

### 2.2 Phase 1（tiny モデル検証）合否一覧
証跡: [`results/phase1/phase1_results.json`](results/phase1/phase1_results.json), [`results/phase1/p1_comp_on_verification.json`](results/phase1/p1_comp_on_verification.json), [`results/phase1/composite_inspection.json`](results/phase1/composite_inspection.json)

| # | 検証項目 | 結果 | 実測値 |
|---|---|---|---|
| 1 | `patch_model` 一致 + Norm 境界値（zeros, 1e-6, low_var, large_amp） | **PASS** | 最大絶対誤差 `0.0` |
| 2 | `torch.export` 通過 | **PASS** | エラーなし |
| 3 | Converter V2 重み解決（実ファイル解決） | **PASS** | `92 / 92` 重み解決 |
| 4a | V2 FP32 Export (`apply_gpu_composites=False`) + `rank <= 4` | **PASS** | model 1,410 / embedder 53 テンソルすべて `rank <= 4` |
| 4b | V2 FP32 Export (`apply_gpu_composites=True`) + FlatBuffer 検査 | **PASS** | model 1,933 テンソルすべて `rank <= 4`。`odml.sdpa_transposed`: Sliding 層 0..2 `is_causal=False`, Full 層 3 `is_causal=True`。`odml.rms_norm`: `eps=1e-5 / 1e-8` 確認 |
| 5a | Raw TFLite 数値一致（Composite OFF vs HF eager） | **PASS** | first `4.47e-8`, decode 8 step max `9.59e-8`, split prefill `4.47e-8` |
| 5b | Raw TFLite 数値一致（Composite ON + `param_tensor` vs HF eager） | **PASS** | first `2.80e-8`, decode 8 step max `9.13e-8`, split prefill `2.80e-8` |
| 6 | NoPE 感度対照（Full 層へ誤って RoPE を付与） | **PASS** | 誤差 `9.33e-3`（正常時の約 20.9 万倍に増大し検出感度を確認） |
| 7 | Externalized Embedder (`embed_norm` 込み検証) | **PASS** | `embed_norm` あり `2.38e-7` vs なし `3.49` |
| 8 | Sliding Window 境界一致（`window=16`, `len=15,16,17,31,32,33`） | **PASS** | Composite OFF max `7.65e-8` / Composite ON max `8.44e-8` |
| 9 | 本番比率 GQA=16 (`16Q/1KV, head_dim=128`) Export + `rank <= 4` | **PASS** | 1,914 テンソルすべて `rank <= 4` |

### 2.3 ビルド一覧（Phase 2a 中間実幅テスト・Phase 2b フル 30B 変換）
証跡: [`results/phase2/conversion_30b_int4_c8192.json`](results/phase2/conversion_30b_int4_c8192.json)

| ビルド名 | 構成 / レシピ | `cache_length` | `prefill_lengths` | ファイルサイズ | 変換時間 | ピーク RAM | 状態 |
|---|---|---:|---|---:|---:|---:|---|
| `realwidth4_int4_c8192`（中間実幅 4 層・実重み、補足実行ログ値‡） | `dynamic_wi4b32_afp32`, `comp=True` | 8192 | `[128, 1024]` | 2.5 GB（`.litertlm`） | 31 分 27 秒 | 19.39 GiB | **成功**（トークナイザ ID 100% 一致・CPU ベンチ完走） |
| **`int4_c8192`（フル 52 層 30B）** | `dynamic_wi4b32_afp32`, `comp=True` | 8192 | `[128, 1024]` | **14.62 GiB**（`15,696,494,592` B） | **3 時間 16 分 09 秒** | **106.32 GiB**（スワップ 0） | **成功**（Exit 0, `Max Context Tokens: 8192`） |
| `int8_c8192`（フル 30B INT8） | `dynamic_wi8_afp32` | 8192 | — | 未測定 | 未測定 | 未測定 | 未実施（INT4 変換・多機種評価を優先し時間・予算枠外） |
| `int4_c32768`（フル 30B 長文 32k） | `dynamic_wi4b32_afp32` | 32768 | — | 未測定 | 未測定 | 未測定 | 未実施（`cache=8192` ビルドを主スコープとしたため） |

**フル 30B 変換の内訳（`int4_c8192`）**:
- `embedder.tflite`: `5.01 GiB` → `embedder_quantized.tflite`: **`721.44 MiB`**
- `model.tflite`: `98.77 GiB` → `model_quantized.tflite`: **`13.91 GiB`**
- `model.litertlm`: **`14.62 GiB` (`15,696,494,592` bytes)**（公式 `Q4_K` GGUF `15,686,273,440` bytes に対し `+9.75 MiB` / `+0.065%`）
- SHA-256: `97ab695b8c3ebd6f14749ecc92ce21d5d3f763cc3b41b4326f3fd1daa9ddde02`
- **パッケージング時の注記**: バンドラは `Chat template opens a generation with '<|start|>assistant' but an assistant turn in history with '<|start|>assistant to=user<|message|>'; using the generation prompt as model prefix.` を出力し、`litert-lm describe` では `Supports Thinking: NO` となる。Phase 3 評価では HF `apply_chat_template` で事前レンダリングした同一プロンプトを `apply_prompt_template=False` で渡して厳密比較した。エンドユーザー向けの対話テンプレート完全再現には別途カスタムテンプレート対応が必要。
- `‡` `realwidth4_int4_c8192`（[`scripts/02a_verify_comp_on_and_realwidth4.py`](scripts/02a_verify_comp_on_and_realwidth4.py)）および下述の変換 VM ディスク使用量（`df -h` 観測値）は中間確認時の実行ログ記録であり、`results/phase2/` に格納している主証跡 JSON はフル 30B ビルドの [`conversion_30b_int4_c8192.json`](results/phase2/conversion_30b_int4_c8192.json) である。

### 2.4 変換・構築で起きたエラーと対処
1. **`Converter V2 is not supported in the current TensorFlow environment` / `stablehlo.custom_call` Lowering 失敗**: `litert-torch-nightly` が TensorFlow 依存を明示しておらず、古い `tf-nightly-cpu` では MLIR Lowering が失敗。`tf-nightly==2.23.0.dev20261203` へ固定して解消。
2. **Sliding 注意の誤分類（Devin レビューで検出）**: `MuseGlimmerTextAttention` が `is_local_attention` を使い `is_sliding` を持たないため、`patch_model` で `is_sliding` / `layer_type` をブリッジし、FlatBuffer 検査で `is_causal=False`（Sliding）/`True`（Full）を確認。
3. **変換ディスク容量**: Converter V2（`model_dtype=float32, keep_temporary_files=True`）は中間 `params.bin` と `model.tflite`（98.77 GiB）により変換ホスト上の `df -h` 観測でピーク時約 319 GiB を消費。500 GB SSD（開始前空き 417 GiB）確保により完走（終了時空き 166 GiB）。
4. **`litert-lm` CLI の非ゼロ未返却**: `litert-lm-nightly==0.22.0.dev20261219` は GPU/NPU 初期化エラー時も exit code 0 を返す挙動を確認したため、[`scripts/04_bench_litertlm.py`](scripts/04_bench_litertlm.py) で致命エラー文字列・必須メトリクス欠損を明示判定するよう修正。

---

## 3. 速度・メモリ比較

> **集計方式とワークロード差に関する注記**: `llama.cpp`（`llama-bench -r 3`）は 3 回の独立反復から算出した **中央値 [最小–最大]** を記載。一方 `litert-lm benchmark --runs 3` は単一プロセス内 3 反復の **CLI 出力平均値** のみを報告する仕様のため、LiteRT-LM 行は CLI 報告値（warmup 込み・`r=3` 平均、一部 CPU 行は `r=2` または `r=1`）であることを明記する。また **Decode の条件差に注意**：LiteRT-LM は各 `prompt長`（128 / 1024 / 4096）の prefill 後に続けて decode を測る一方、`llama-bench` の `tg256`（`49.87` / `82.88` / `15.92 tok/s`）は **`n_prompt=0, n_gen=256` の独立ゼロコンテキスト decode** である（下表では独立行に分離して記載）。`llama.cpp` の TTFT は RTX PRO 6000 のみ `llama-server` の実測 `prompt_ms`、他機材は `n_prompt / pp_tps` の導出値（`*導出`）。さらに LiteRT-LM（PTQ `dynamic_wi4b32_afp32`）と `llama.cpp`（公式 QAD `Q4_K`）は量子化方式・ランタイム実装が異なるため、純粋なフォーマット比較ではなくエンドツーエンド実装比較として解釈する必要がある。

証跡: [`results/phase4/litert_win_rtx5070ti.json`](results/phase4/litert_win_rtx5070ti.json), [`results/phase4/llamacpp_win_rtx5070ti.json`](results/phase4/llamacpp_win_rtx5070ti.json), [`results/phase4/litert_int4_pro6000_bench.json`](results/phase4/litert_int4_pro6000_bench.json), [`results/phase3/llamacpp_rtx_pro_6000_summary.json`](results/phase3/llamacpp_rtx_pro_6000_summary.json), [`results/llamacpp_colab_l4.json`](results/llamacpp_colab_l4.json), [`results/phase4/litert_int4_colab_l4_bench.json`](results/phase4/litert_int4_colab_l4_bench.json), [`results/phase4/litert_int4_cpu_32vcpu_bench.json`](results/phase4/litert_int4_cpu_32vcpu_bench.json)

### 3.1 主要速度・メモリ一覧
| 機材 | エンジン | ビルド / 量子化 | バックエンド | prompt長 | TTFT (s) | prefill tok/s | decode tok/s | ピーク VRAM (GiB) | ピーク RAM (GiB) | 初回 init (cold / warm, s) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 5070 Ti (16 GB, Win11) | **LiteRT-LM** | PTQ INT4 (`c8192`) | `gpu` (WebGPU) | 128 | 0.74 | 259.29 | **33.92** | 15.32 (`15,692 MiB`) | 7.18 | 96.79 / **11.56** |
| RTX 5070 Ti (16 GB, Win11) | **LiteRT-LM** | PTQ INT4 (`c8192`) | `gpu` (WebGPU) | 1024 | 2.92 | 355.35 | **30.68** | 15.34 (`15,710 MiB`) | 9.56 | 96.79 / 11.76 |
| RTX 5070 Ti (16 GB, Win11) | **LiteRT-LM** | PTQ INT4 (`c8192`) | `gpu` (WebGPU) | 4096 | 9.03 | 455.44 | **31.18** | 15.34 (`15,713 MiB`) | 6.08 | 96.79 / 11.82 |
| RTX 5070 Ti (16 GB, Win11) | **`llama.cpp`** | 公式 Q4_K (QAD) | CUDA (`-ngl 999 -fa 1`) | 128 (`n=0`) | 0.064* | 1989.93 [1918.75–2001.35] | — | 14.67 (`15,020 MiB`) | — | — |
| RTX 5070 Ti (16 GB, Win11) | **`llama.cpp`** | 公式 Q4_K (QAD) | CUDA (`-ngl 999 -fa 1`) | 1024 (`n=0`) | 0.436* | 2345.93 [2327.04–2349.78] | — | 14.67 (`15,020 MiB`) | — | — |
| RTX 5070 Ti (16 GB, Win11) | **`llama.cpp`** | 公式 Q4_K (QAD) | CUDA (`-ngl 999 -fa 1`) | 4096 (`n=0`) | 1.809* | 2264.77 [2263.46–2269.30] | — | 14.67 (`15,020 MiB`) | — | — |
| RTX 5070 Ti (16 GB, Win11) | **`llama.cpp`** | 公式 Q4_K (QAD) | CUDA (`-ngl 999 -fa 1`) | 0 (`tg256` 独立) | — | — | **49.87** [49.86–49.87] | 14.67 (`15,020 MiB`) | — | — |
| RTX 5070 Ti (16 GB, Win11) | **LiteRT-LM** | PTQ INT4 (`c8192`) | `cpu` (Ryzen 9, `d=64, r=2`) | 128 | 5.15 | 26.34 | 3.49 | —† | 16.58 | 102.75 / 30.69 |
| RTX 5070 Ti (16 GB, Win11) | **LiteRT-LM** | PTQ INT4 (`c8192`) | `cpu` (Ryzen 9, `d=64, r=2`) | 1024 | 44.93 | 22.97 | 3.04 | —† | 16.90 | 102.75 / 30.38 |
| RTX 5070 Ti (16 GB, Win11) | **LiteRT-LM** | PTQ INT4 (`c8192`) | `cpu` (Ryzen 9, `d=64, r=1`) | 4096 | 172.83 | 23.75 | 2.77 | —† | 16.96 | 102.75 / 31.14 |
| RTX 5070 Ti (16 GB, Win11) | **`llama.cpp`** | 公式 Q4_K (QAD) | CPU (`-ngl 0, r=2`) | 128 / 0 (`tg32`) | 2.127* | 60.17 [59.27–61.07] | 3.38 [3.33–3.44] | — | — | — |
| RTX PRO 6000 (96 GB, Linux) | **`llama.cpp`** | 公式 Q4_K (QAD) | CUDA (`sm_120a, -ngl 999`) | 128 (`n=0`) | **0.054** [0.051–0.055] | 3434.89 [3195.87–3442.54] | — | 15.08 (`15,441 MiB`) | — | — |
| RTX PRO 6000 (96 GB, Linux) | **`llama.cpp`** | 公式 Q4_K (QAD) | CUDA (`sm_120a, -ngl 999`) | 1024 (`n=0`) | **0.237** [0.236–0.238] | 4997.51 [4923.37–4997.90] | — | 15.08 (`15,441 MiB`) | — | — |
| RTX PRO 6000 (96 GB, Linux) | **`llama.cpp`** | 公式 Q4_K (QAD) | CUDA (`sm_120a, -ngl 999`) | 4096 (`n=0`) | **0.888** [0.886–0.889] | 4905.51 [4904.56–4906.33] | — | 15.08 (`15,441 MiB`) | — | — |
| RTX PRO 6000 (96 GB, Linux) | **`llama.cpp`** | 公式 Q4_K (QAD) | CUDA (`sm_120a, -ngl 999`) | 0 (`tg256` 独立) | — | — | **82.88** [82.86–82.88] | 15.08 (`15,441 MiB`) | — | — |
| RTX PRO 6000 (96 GB, Linux) | **LiteRT-LM** | PTQ INT4 (`c8192`) | `cpu` (20 vCPU) | 128 | 2.64 | 50.38 | **10.04** | 0.00 | 16.81 | 62.56 / 32.68 |
| RTX PRO 6000 (96 GB, Linux) | **LiteRT-LM** | PTQ INT4 (`c8192`) | `cpu` (20 vCPU) | 1024 | 20.70 | 49.78 | 8.03 | 0.00 | 17.08 | 62.56 / 32.89 |
| RTX PRO 6000 (96 GB, Linux) | **LiteRT-LM** | PTQ INT4 (`c8192`) | `cpu` (20 vCPU) | 4096 | 89.24 | 45.98 | 6.50 | 0.00 | 17.10 | 62.56 / 33.01 |
| Google Colab L4 (22.5 GiB) | **`llama.cpp`** | 公式 Q4_K (QAD) | CUDA (`sm_89, -ngl 999`) | 128 (`n=0`) | 0.164* | 780.02 [777.98–806.51] | — | 14.69 (`15,044 MiB`) | — | — |
| Google Colab L4 (22.5 GiB) | **`llama.cpp`** | 公式 Q4_K (QAD) | CUDA (`sm_89, -ngl 999`) | 1024 (`n=0`) | 1.119* | 915.49 [913.81–917.17] | — | 14.69 (`15,044 MiB`) | — | — |
| Google Colab L4 (22.5 GiB) | **`llama.cpp`** | 公式 Q4_K (QAD) | CUDA (`sm_89, -ngl 999`) | 4096 (`n=0`) | 4.604* | 889.69 [884.53–894.11] | — | 14.69 (`15,044 MiB`) | — | — |
| Google Colab L4 (22.5 GiB) | **`llama.cpp`** | 公式 Q4_K (QAD) | CUDA (`sm_89, -ngl 999`) | 0 (`tg256` 独立) | — | — | **15.92** [15.73–15.96] | 14.69 (`15,044 MiB`) | — | — |
| Google Colab L4 (22.5 GiB) | **`llama.cpp`** | 公式 Q4_K (QAD) | CPU (`-ngl 0, 6T, d=32`) | 128 | 3.141* | 40.75 [40.42–41.09] | 2.52 [2.51–2.52] | 0.00 | — | — |
| Google Colab L4 (22.5 GiB) | **LiteRT-LM** | PTQ INT4 (`c8192`) | `cpu` (12 vCPU, `d=64, r=2`) | 128 | 7.08 | 19.06 | 2.76 | 0.00 | 16.80 | 165.06 / 83.78 |
| Google Colab L4 (22.5 GiB) | **LiteRT-LM** | PTQ INT4 (`c8192`) | `cpu` (12 vCPU, `d=64, r=2`) | 1024 | 55.41 | 18.61 | 2.56 | 0.00 | 17.07 | 165.06 / 83.82 |
| Linux 32 vCPU (256 GiB) | **LiteRT-LM** | PTQ INT4 (`c8192`) | `cpu` (32 vCPU) | 128 | 5.87 | 22.99 | 3.29 | — | 16.81 | 101.78 / 55.02 |
| Linux 32 vCPU (256 GiB) | **LiteRT-LM** | PTQ INT4 (`c8192`) | `cpu` (32 vCPU) | 1024 | 45.73 | 22.55 | 3.14 | — | 17.08 | 101.78 / 54.99 |
| Linux 32 vCPU (256 GiB) | **LiteRT-LM** | PTQ INT4 (`c8192`) | `cpu` (32 vCPU) | 4096 | 196.86 | 20.85 | 2.52 | — | 17.10 | 101.78 / 55.59 |
| 全機材 (`p=16384`) | 両エンジン | `c32768` | — | 16384 | 未測定 | 未測定 | 未測定 | 未測定 | 未測定 | 未測定（`c8192` スコープ外） |

† Windows CPU ベンチ実行中に別プロセス（無関係な GPU ワークロード）が稼働したため、同 CPU 行のシステム全体 VRAM カウンタは除外（GPU / NPU 行は GPU 空き状態で測定）。なお Windows GPU のキャッシュ実サイズは ML Drift weight cache `13.25 GB` + program cache `19.52 MB`、CPU XNNPACK cache `14.94 GB` だった。

### 3.2 RTX 5070 Ti（16 GB VRAM）境界スイープ（`llama.cpp` 部分オフロード）
| `-ngl`（全 52 層中） | ピーク専用 VRAM (MiB) | Windows 共有 GPU メモリ (MiB) | PP128 (tok/s) | TG64 (tok/s) | 備考 |
|---:|---:|---:|---:|---:|---|
| **999（全層）** | **14,572**（フルベンチ時 15,020） | 96（フル時 150） | **1,864.32** | **49.86** | 16 GB 専用 VRAM に収まり最適（スイープ `TG64` で `-ngl 46` 比 **2.81 倍**、フルベンチ `TG256` で **2.79 倍**） |
| 46 | 12,772 | 96 | 365.87 | 17.72 | 6 層 CPU 退避だけで Decode 速度が 1/2.8 に低下 |
| 42 | 11,728 | 96 | 247.86 | 13.36 | |
| 38 | 10,702 | 96 | 189.08 | 10.19 | |
| 32 | 9,144 | 96 | 138.81 | 7.64 | |
| 0 | 1,128 | 96 | 59.28 | 3.40 | CPU のみ |

---

## 4. 動かなかった組み合わせ

| 機材 | エンジン | バックエンド | エラー（1 行要約） | 証跡パス |
|---|---|---|---|---|
| Google Colab L4（22.49 GiB Ada, Linux） | LiteRT-LM | `gpu` (WebGPU) | `VK_ERROR_INCOMPATIBLE_DRIVER` / `vkCreateInstance: Found no drivers!`（NVIDIA Vulkan ICD 不在） | [`results/phase4/litert_int4_colab_l4_bench.json`](results/phase4/litert_int4_colab_l4_bench.json) |
| RTX PRO 6000（96 GB Blackwell, Linux） | LiteRT-LM | `gpu` (WebGPU) | `VK_ERROR_INCOMPATIBLE_DRIVER` / `No adapters found`（ヘッドレスコンテナに Vulkan ICD 不在） | [`results/phase4/litert_int4_pro6000_bench.json`](results/phase4/litert_int4_pro6000_bench.json) |
| Google Colab L4（22.49 GiB Ada, Linux） | LiteRT-LM | `npu` (TensorRT-RTX 1.7.1) | tiny INT4 (`comp_on` / `comp_off`) で `SIGSEGV (rc=139)`（補足診断 `scripts/01b–01d` では tiny INT8 でも `libtensorrt_rtx.so.1 -> cuLaunchKernel` で同一クラッシュを確認） | [`results/phase1/backend_smoke_colab_l4.json`](results/phase1/backend_smoke_colab_l4.json) |
| RTX 5070 Ti（16 GB Blackwell, Win11） | LiteRT-LM | `npu` (TensorRT-RTX 1.7.1) | フル 30B warmup 中に `nvcuda64.dll`（offset `0x16ff19`）で `0xC0000005` アクセス違反（ピーク VRAM 15,690 MiB；Phase 1 の tiny 検証でも同種の `0xC0000005` を観測） | [`results/phase4/litert_win_rtx5070ti.json`](results/phase4/litert_win_rtx5070ti.json) |
| **RTX PRO 6000（96 GB Blackwell, Linux）** | LiteRT-LM | `npu` (TensorRT-RTX 1.7.1) | フル 30B warmup 26.68s・ピーク VRAM **15.50 GiB / 96 GiB** で `SIGSEGV (signal 11 / rc=139)` — **16 GB VRAM 不足ではなく SDK/ドライバ境界の決定的クラッシュと確定** | [`results/phase4/litert_int4_pro6000_npu_bench.json`](results/phase4/litert_int4_pro6000_npu_bench.json) |
| Apple Silicon Mac（M4, 16 GB 統合メモリ） | LiteRT-LM | `gpu` (Metal) | `--max-num-tokens 512 --cache no` で warmup 開始 52.1s 時点にモデルロード＋KV/作業領域展開によるスワップ増分 **+8.15 GiB** を超過し安全中断 | [`results/phase4/litert_int4_mac_m4_16gb.json`](results/phase4/litert_int4_mac_m4_16gb.json) |
| Apple Silicon Mac（M4, 16 GB 統合メモリ） | LiteRT-LM | `cpu` (XNNPACK/YNNPACK) | `allow_blockwise was not true` の YNNPACK フォールバックログが繰り返され、120s タイムアウトまでに初回トークン未到達・安全中断（プロセス RSS `0.563 GiB`, swap 増分 `0.0 GiB`） | [`results/phase4/litert_int4_mac_m4_16gb.json`](results/phase4/litert_int4_mac_m4_16gb.json) |

※ なお `litert-torch` 側には NVIDIA 専用 NPU ターゲットが存在しないため、TensorRT-RTX（`--backend npu`）は通常の `cpu_gpu` ビルド（`model.litertlm`）に対する実行時 AOT コンパイルでの検証結果である。補足診断（[`scripts/01b_npu_diag_colab.py`](scripts/01b_npu_diag_colab.py)–[`01d_gdb_npu.py`](scripts/01d_gdb_npu.py)）の実行ログでは、tiny INT4 の `prefill` サブグラフで `tfl.fully_connected`（32 件）と `shlo.composite` が非対応判定され 13 パーティションへ分割された一方、tiny INT8 では `decode` 258/258・`prefill` 276/276 が単一パーティション化され、それでも双方とも初回 `cuLaunchKernel` で同一の SIGSEGV を起こした。

---

## 5. 破綻チェック

### 5.1 初回トークン logits（24 プロンプト：日 8・英 8・コード 8、語彙 202,048）
証跡: [`results/phase3/hf_bf16_summary.json`](results/phase3/hf_bf16_summary.json), [`results/phase3/litert_int4_c8192_logits_summary.json`](results/phase3/litert_int4_c8192_logits_summary.json), [`results/phase3/llamacpp_rtx_pro_6000_summary.json`](results/phase3/llamacpp_rtx_pro_6000_summary.json)

> **構造的縮退に関する重要な注記**: 公式チャットテンプレートの末尾は `<|start|>assistant` であり、Muse-Glimmer は直後に必須のルーティング接頭辞 ` to=self<|message|>` を出力するため、**全 24 プロンプトで HF BF16 参照の argmax がトークン 328（`" to"`）に集中**した。このため `top-1 一致率` と `初回トークン KL` は強制ルーティング先頭の安定性しか測れず、意味的忠実度の主要根拠にはならない。以下では **Pearson 相関（平均・中央値 [最小–最大]）**・**Top-5 重なり**・**5.2 節の厳密トークン ID Teacher-Forced PPL** を主指標として評価する。

| 比較（vs HF BF16 SDPA） | top-1 一致 | top-5 重なり（平均） | KL（平均、補助指標） | Pearson 相関 平均（中央値 [最小–最大]） | NaN / Inf |
|---|---:|---:|---:|---|---:|
| HF BF16 eager vs sdpa（ノイズの床） | 100.0% (24/24) | 0.8833 | `1.17e-07` | 0.9902 (`0.9989 [0.8138–0.9995]`) | 0 |
| **LiteRT PTQ INT4 (`int4_c8192`) vs HF** | **100.0% (24/24)** | **0.5417** | `1.90e-06` | **0.8729** (`0.9138 [0.7478–0.9540]`) | **0** |
| LiteRT INT8 vs HF | 未測定 | 未測定 | 未測定 | 未測定 | 未測定 |
| `llama.cpp` 公式 Q4_K (QAD) vs HF | 100.0% (24/24) | 0.5500 | `7.40e-06` | 0.8932 (`0.9212 [0.7300–0.9479]`) | 0 |

自前 PTQ INT4（`dynamic_wi4b32_afp32`）は、公式 QAD 量子化 `Q4_K` と極めて近い Pearson 相関中央値（`0.9138` vs `0.9212`、差 `0.0074`）および Top-5 重なり（`0.5417` vs `0.5500`）を示し、NaN/Inf は 0 件だった。なお事前コミット閾値 [`eval/thresholds.json`](eval/thresholds.json) の `int4_min_pearson_r: 0.95` は、202,048 語彙のテールを含む全語彙 Pearson 平均では LiteRT PTQ INT4（`0.8729`）・公式 QAD `Q4_K`（`0.8932`）ともに未達だった一方、`nan_inf == 0` および `kl_mean << 0.50` は双方とも通過した。

### 5.2 Teacher-Forced PPL および 21 プロンプト Greedy 生成（日 6 / 英 6 / コード 6 / 算数 3）
証跡: [`results/phase3/hf_bf16_summary.json`](results/phase3/hf_bf16_summary.json), [`results/phase3/hf_bf16_aux_diagnostics.json`](results/phase3/hf_bf16_aux_diagnostics.json), [`results/phase3/litert_int4_c8192_gpu_summary.json`](results/phase3/litert_int4_c8192_gpu_summary.json), [`results/phase3/litert_int4_c8192_cpu_summary.json`](results/phase3/litert_int4_c8192_cpu_summary.json), [`results/phase3/llamacpp_q4k_generations.jsonl`](results/phase3/llamacpp_q4k_generations.jsonl), [`results/phase3/llamacpp_rtx_pro_6000_regraded_from_token_ids.json`](results/phase3/llamacpp_rtx_pro_6000_regraded_from_token_ids.json)

#### Teacher-Forced Perplexity（全エンジン同一トークン ID 列・`+BOS` 揃い確認済み）
| ドメイン（ターゲット長） | HF BF16 参照 | `llama.cpp` 公式 Q4_K | **LiteRT INT4 GPU** | **LiteRT INT4 CPU** |
|---|---:|---:|---:|---:|
| 日本語（438 tok） | 5.5502 | 5.8669 (`+5.7%`) | **5.9544** (`+7.3%`) | 6.2036 (`+11.8%`) |
| 英語（282 tok） | 8.9060 | 9.7349 (`+9.3%`) | **9.5109** (`+6.8%`) | 9.8648 (`+10.8%`) |
| コード（549 tok） | 1.3009 | 1.3228 (`+1.7%`) | **1.2978** (`-0.2%`) | 1.3124 (`+0.9%`) |

#### 21 プロンプト Greedy 生成（`top_k=1`, 最大 1,024 トークン、`reasoning_effort='low'`）
| 項目 | LiteRT INT4 GPU | LiteRT INT4 CPU | LiteRT INT8 | `llama.cpp` Q4_K* | HF BF16 |
|---|---:|---:|---:|---:|---:|
| 文字化け（U+FFFD）件数 | **0 / 21** | **0 / 21** | 未測定 | 0 / 21 | 0 / 21 |
| 繰り返し検出（事前コミット基準） | **0 / 21** | **0 / 21** | 未測定 | 0 / 21‡ | 0 / 21 |
| 補助診断：非空白単文字最長連続 | **4**（ループなし） | **4**（ループなし） | 未測定 | **532**（`gen_jp_05` で「億」反復） | 4 |
| 正常停止率（`< 1024` tok） | **95.2% (20/21)**† | **100.0% (21/21)** | 未測定 | 95.2% (20/21)* | 100.0% (21/21) |
| 日本語 CJK 率の最小値 | **70.31%** | **67.24%** | 未測定 | 66.78%* | 70.66% |
| コード AST 構文合格 | **6 / 6** | **6 / 6** | 未測定 | 6 / 6 | 6 / 6 |
| コード assert 実行合格 | **6 / 6** | **6 / 6** | 未測定 | 6 / 6 | 6 / 6 |
| 算数正解数 | **3 / 3** | **3 / 3** | 未測定 | 3 / 3 | 3 / 3 |
| HF との先頭 64 トークン一致率（平均） | 37.13% | 39.36% | 未測定 | 63.02% | 100.0% |

- `*` `llama.cpp` の生 `llama-server` 出力は `--special` 未指定で `<|eom|>` を除去し `stopped_eos` も廃止されていたため、保存済み [`llamacpp_q4k_generations.jsonl`](results/phase3/llamacpp_q4k_generations.jsonl) の `gen_token_ids` を [`scripts/03d_regrade_generations.py`](scripts/03d_regrade_generations.py) で特殊トークン付きテキストへ再復元して公平に集計（[`llamacpp_rtx_pro_6000_regraded_from_token_ids.json`](results/phase3/llamacpp_rtx_pro_6000_regraded_from_token_ids.json)）。HF BF16 の単文字連続最大値 `4` も同スクリプトで算出（[`hf_bf16_aux_diagnostics.json`](results/phase3/hf_bf16_aux_diagnostics.json)）。
- `†` LiteRT INT4 GPU で上限 1,024 トークンに到達した 1 件（`gen_jp_05`）は末尾 4-gram ユニーク率 `0.9742`・最長連続文字 `3` で破綻はなく、丁寧な日本語解説の途中で上限到達したのみ（同プロンプトは HF BF16 でも 931 トークン、LiteRT CPU では 897 トークンで正常停止）。
- `‡` 公式 `llama.cpp` Q4_K の `gen_jp_05` は回答後半で「億」を 532 文字連続出力して上限 1,024 トークンへ到達した（事前コミットの 4-gram 全体ユニーク率閾値 `<0.3` には前半の正常文により該当しなかったためゲート自体は通過だが、定性的劣化事例として補助記録）。

### 5.3 長文コンテキスト（パスキー課題・`sliding_window=2048` 検証）
証跡: [`results/phase3/passkey_8k_rtx5070ti.json`](results/phase3/passkey_8k_rtx5070ti.json), [`results/phase3/passkey_7k_isolation_rtx5070ti.json`](results/phase3/passkey_7k_isolation_rtx5070ti.json)

> **採点基準の注記**: 実測 JSON（`max_output_tokens=160`）の生出力末尾に対し、**厳密正解（`<|eom|>` 以降の最終回答チャネルに 6 桁キーが完全一致）** と **生テキスト含有（`to=self` 思考部を含む出力内でのキー再現）** を分離して集計した（[`scripts/03c_passkey_eval.py`](scripts/03c_passkey_eval.py) は今後厳密正解を既定とし、`--activation-data-type` / `--ringbuffers-local-attention` / `--max-output-tokens 512` をサポートするよう更新済み）。

| 長さ（実トークン） | 位置 | 末尾距離 | 窓外 (`>2048`) か | LiteRT INT4 GPU（厳密 / 生再現） | `llama.cpp` Q4_K CUDA（厳密） | HF BF16 |
|---|---|---:|---|---:|---:|---:|
| 1k (`974`) | Start / Mid / End | 859 / 475 / 91 | 窓内 | **9 / 9** (`9/9`) | 9 / 9 | 未測定 |
| 4k (`3,926`) | **Start** | **3,571** | **はい（窓外）** | **3 / 3** (`3/3`) | 3 / 3 | 未測定 |
| 4k (`3,926`) | Middle | 1,939 | いいえ（窓内） | **3 / 3** (`3/3`) | 3 / 3 | 未測定 |
| 4k (`3,926`) | End | 331 | いいえ（窓内） | **1 / 3** (`3/3`※) | 3 / 3 | 未測定 |
| 7k (`6,878`) | Start | 6,283 | はい（窓外） | **0 / 3** (`0/3`, `to to to...`) | 3 / 3 | 未測定 |
| 7k (`6,878`) | Middle | 3,427 | はい（窓外） | **0 / 3** (`0/3`, `to to to...`) | 3 / 3 | 未測定 |
| 7k (`6,878`) | End | 571 | **いいえ（窓内）** | **0 / 3** (`0/3`, `to to to...`) | 3 / 3 | 未測定 |
| 16k / 30k | Start / Mid / End | — | はい（窓外） | 未測定（`c8192` スコープ外） | 未測定（`c8192` 対照外） | 未測定 |

※ `4k End` のうち 2 試行は `to=self` 思考内で正確なキー（`789841`, `627794`）を引用しつつ `max_output_tokens=160` 上限に到達し `<|eom|>` 前の途中打ち切りとなったため、厳密正解は `1/3`（4k まで計 **16/18 厳密正解**・18/18 生テキスト再現）。

#### 7k 崩壊の原因切り分け診断（同一プロンプト `6,878 tok`, `position=end`, `passkey=635883`, `max_output_tokens=48`）
| 実行条件 | 対象長（実 tok） | 48 tok 診断結果 | 所要時間 (s) | 出力挙動（先頭 48 tok） |
|---|---:|---|---:|---|
| GPU 既定（FP16） | 4k (`3,926`) | 崩壊なし・キー引用 | 11.79 | 思考内で `The pass key is 635883` を正確に再現 |
| GPU 既定（FP16） | 4.5k (`4,310`) | **崩壊（反復）** | 11.33 | 最初の劣化（プロンプト文反復） |
| GPU 既定（FP16） | 5k (`4,910`) | **崩壊（`to` 反復）** | 13.50 | 最初の純粋 `to to to...` 崩壊 |
| GPU 既定（FP16） | 6k (`5,894`) | 劣化（桁重複） | 15.41 | 非単調に桁重複（`635883883`） |
| GPU 既定（FP16） | 7k (`6,878`) | **崩壊（`to` 反復）** | 17.89 | `to to to...` 完全崩壊 |
| GPU `use_ringbuffers_local_attention=False` | 7k (`6,878`) | **崩壊（`to` 反復）** | 20.25 | 同一の `to to to...` 崩壊（リングバッファ原因を除外） |
| **GPU `ActivationDataType.FLOAT32`** | 7k (`6,878`) | **崩壊解消・キー引用** | 264.13（14.8 倍） | 崩壊なし、`The pass key is 635883. Remember it. 635883 is the pass key.` を再現 |
| **CPU（XNNPACK）** | 7k (`6,878`) | **崩壊解消・キー引用** | 414.80 | 崩壊なし、`The pass key is 635883. Remember it. 635883 is the pass key.` を再現 |

**解釈**: `4k Start`（距離 3,571 > 窓 2,048）の 3/3 厳密正解により、変換した NoPE 13 層が窓外を正しく参照できていることが確認された。さらに 7k（`6,878 tok`）での 48 tok 診断において、GPU `FLOAT32` および CPU の双方で `to to to...` 崩壊が完全に消滅し正確なキー文字列を再現した一方、`use_ringbuffers_local_attention=False` では同一崩壊が再現された（なお 48 tok 上限の診断であるため最終 `<|eom|>` 回答完了までは未検証）。この結果から、4.3k 以降の崩壊は **GPU 既定 FP16 活性パス固有の数値不安定性**（`use_rope_composite` 未使用の Sliding RoPE 角度の FP16 丸め誤差、および/または `post_norm_eps=1e-8` の FP16 最小非正規数 `~6e-8` 下限割れと整合）が主因と強く示唆される。長文 GPU 運用には `rope_composite` 適用（FP32 角度計算）などの追加パッチおよび十分な出力トークン上限での再検証が必要となる。

---

## 6. メリット / デメリット

### メリット
- **16 GB GPU の WebGPU で 30B INT4 が実用速度で動作**: Windows 11 + RTX 5070 Ti（16 GB）で専用 VRAM `15.34 GiB` に収まり、`p=128` 後の Decode **33.92 tok/s**（同一 GPU の `llama.cpp` 独立ゼロコンテキスト CUDA `49.87 tok/s` 比 **68.0%**）を達成（表 3.1）。
- **公式 QAD GGUF と同サイズ・同等〜優位の短文品質**: 自前 PTQ INT4（`14.62 GiB`）は公式 QAD `Q4_K`（`14.61 GiB`）と 0.065% 差のサイズで、Teacher-Forced PPL は英語 `9.51`（Q4_K `9.73`）・コード `1.30`（Q4_K `1.32`）、21 件生成では文字化け・反復ループともに **0 件**・コード assert **6/6**・算数 **3/3**（表 5.2）。
- **ディスクキャッシュによる高速な 2 回目起動**: RTX 5070 Ti GPU で Cold Init `96.79s` → Warm Init **`11.56s`**（8.37 倍高速化）、Linux 20 vCPU でも `62.56s` → `32.68s`（表 3.1）。
- **最小限の `ModelExtension`（164 行）で再現可能**: ソースモデルの重み名を変えずに Converter V2 へ統合でき、Phase 1 の Composite ON 数値一致（first/split `2.80e-8`, decode 8 step max `9.13e-8`, sliding boundary max `8.44e-8`）から 30B フル変換まで一貫して再現可能（表 2.2・2.3）。

### デメリット
- **長文（>= 4.3k）の GPU FP16 崩壊**: GPU 既定（FP16 活性）では 4.3k〜7k で `to to to...` 崩壊が発生し、48 tok 診断での `FLOAT32` 回避時は約 **14.8 倍低速化**する（表 5.3）。同条件で `llama.cpp` Q4_K は 27/27（100%）厳密正解。
- **Prefill 速度が `llama.cpp` CUDA に大きく劣る**: RTX 5070 Ti 上で LiteRT GPU の Prefill は `259–455 tok/s` であり、`llama.cpp` CUDA 中央値 `1,990–2,346 tok/s` に比べ約 **1/5〜1/8**（表 3.1）。
- **TensorRT-RTX（`--backend npu`）とヘッドレス Linux GPU が未動作**: NVIDIA TensorRT-RTX 1.7.1 は L4 / RTX 5070 Ti / RTX PRO 6000（96 GB）の全 3 GPU で `SIGSEGV` / `0xC0000005` クラッシュ。また Colab L4 やヘッドレス Linux コンテナでは Vulkan ICD 不在で WebGPU が起動不可（表 4）。
- **変換コストとキャッシュ容量が大きい**: フル 30B 変換に **3 時間 16 分**・ピーク RAM **106.32 GiB**（ホスト `df -h` 観測のピーク使用 SSD 約 319 GiB）を要し（Colab L4 の 52.9 GiB RAM では不可）、さらに実行時ディスクキャッシュが GPU `13.27 GB` / CPU `14.94 GB` 追加で必要（表 2.3・3.1）。
- **チャットテンプレート / 思考モードのパッケージング差分**: バンドラの仕様上 `Supports Thinking: NO` となり、HF と同じ `to=self` / `to=user` 対話制御をエンドユーザー向けにそのまま再現するには追加テンプレート調整が必要（2.3 節）。

### 条件つきで言えること / 言えないこと
- **量子化の違い**: LiteRT-LM は事後量子化（PTQ `dynamic_wi4b32_afp32`）、`llama.cpp` は公式 QAD 量子化（`Q4_K`）であり、品質差は純粋なランタイム差ではなく「量子化方式＋実装差」の合算である。
- **速度の集計・ワークロード条件**: LiteRT-LM は `litert-lm benchmark --runs 3` の CLI 平均値（prefill 後 decode）、`llama.cpp` は独立反復の中央値 [最小–最大]（`tg256` は `n_prompt=0` の独立 decode）である。
- **未測定スコープ**: `int8_c8192`・`int4_c32768` ビルド、16k/30k 長文パスキー、`p=16384` ベンチ、7k `FLOAT32` での 512 tok 完全回答検証、および `rope_composite` パッチ適用後の再変換 A/B は未測定である。

---

## 7. 再現手順

### 7.1 Phase 1（tiny 一致・NoPE・Composite 検査 — Colab L4 等で実行可）
```bash
uv venv --python 3.11 .venv_convert
uv pip install --python .venv_convert/bin/python -r requirements/convert.txt
.venv_convert/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('meta-models/Muse-Glimmer-1.5-30B', local_dir='./muse_meta', allow_patterns=['config.json', 'generation_config.json', 'processor_config.json', 'model.safetensors.index.json', 'tokenizer*', 'chat_template*', '*.jinja'])"
.venv_convert/bin/python tests/test_tiny.py ./muse_meta ./phase1_out
```

### 7.2 Phase 2（フル 52 層 30B INT4 変換 — Linux x86_64, RAM >= 192 GiB, 空き SSD >= 400 GB）
```bash
bash scripts/02b_convert_30b.sh /path/to/Muse-Glimmer-1.5-30B ./out/int4_c8192 dynamic_wi4b32_afp32 8192
```

### 7.3 Phase 3 & 4（評価・ベンチマーク）
```bash
uv venv --python 3.11 .venv_rt
uv pip install --python .venv_rt/bin/python -r requirements/runtime.txt
.venv_rt/bin/litert-lm describe ./out/int4_c8192/model.litertlm
.venv_rt/bin/python scripts/04_bench_litertlm.py \
  --litert-lm-bin .venv_rt/bin/litert-lm \
  --model ./out/int4_c8192/model.litertlm \
  --backends gpu cpu \
  --prefill-lens 128 1024 4096 --decode-len 256 --runs 3 --max-num-tokens 8192 \
  --hardware-label "Target GPU/CPU" --out-json ./bench_out.json
```

---

## 8. X 投稿用の素材（事実のみ）

- **見出し（1 行）**: Muse Glimmer 1.5 30B を自前拡張で LiteRT-LM（`.litertlm`）へ変換し、RTX 5070 Ti 16 GB・RTX PRO 6000・Colab L4・Mac 16 GB で実測し、NVIDIA 3 機種で `llama.cpp` と比較した
- **実測の数字 3 つ（条件つき）**:
  1. フル 52 層 30B INT4 変換（`cache=8192`）は 256 GiB RAM Linux で **3 時間 16 分・ピーク RAM 106.32 GiB**、最終サイズ **14.62 GiB**（公式 Q4_K GGUF 14.61 GiB とほぼ同サイズ）。
  2. Windows 11 + RTX 5070 Ti（16 GB）で LiteRT-LM `--backend gpu`（WebGPU）が専用 VRAM **15.34 GiB** に収まり `p=128` 後 **Decode 33.92 tok/s**（同 GPU の `llama.cpp` 独立ゼロコンテキスト CUDA 49.87 tok/s 比 **68%**、Warm 起動 11.56s）。
  3. 長文パスキー（1k/4k/7k）で 4k 窓外（距離 3,571 > 2,048）は **3/3 厳密正解**した一方、GPU 既定（FP16 活性）では **4.3k〜7k で反復崩壊**（48 tok 診断で GPU `FLOAT32` または CPU は崩壊を解消しキーを再現）。
- **メリット 2 つ**:
  1. 164 行の `ModelExtension` で 30B ハイブリッド注意モデルを変換でき、短文 PPL（JA 5.95 / EN 9.51 / Code 1.30）・コード assert 6/6・算数 3/3 と公式 Q4_K 同等の品質を維持。
  2. WebGPU 経由ながら 16 GB GPU で 30B INT4 が 30–34 tok/s で動作し、2 回目起動もキャッシュで 96.8s → 11.6s に短縮。
- **デメリット 2 つ**:
  1. 現行 nightly の GPU 既定 FP16 活性では 4.3k 以降の長文で崩壊し、48 tok 診断での FP32 回避は約 14.8 倍遅い。また Prefill は `llama.cpp` CUDA 中央値の約 1/5〜1/8。
  2. NVIDIA TensorRT-RTX（`--backend npu`）は L4・RTX 5070 Ti・RTX PRO 6000（96 GB）の全 3 GPU でクラッシュし、ヘッドレス Linux GPU も Vulkan ICD 不在で未動作。
- **注意書き 1 つ**: LiteRT-LM は事後量子化（PTQ INT4, CLI 平均・prefill 後 decode）、`llama.cpp` は公式 QAD（Q4_K, 独立反復中央値・`tg256` はゼロコンテキスト）であり、品質・速度は量子化方式とランタイム実装差を含む `cache=8192` ビルドでの実測値（nightly `2026-12-19/20` 時点）。

---

## 付録: `src/muse_glimmer_extension.py` 全文

```python
"""litert-torch ModelExtension for meta-models/Muse-Glimmer-1.5-30B (text decoder).

Design principles:
- Preserve all parameter names unchanged so v2 streaming weight loading resolves directly
  from the Hugging Face safetensors checkpoint.
- Patch the three RMSNorm variants faithfully:
  1. MuseGlimmerTextCenteredRMSNorm: (1 + weight) scaling in fp32 (input/pre_ff eps=1e-5,
     post_attn/post_ff eps=1e-8).
  2. MuseGlimmerRMSNorm (with_scale=True): direct weight scaling in fp32 (final norm).
  3. MuseGlimmerRMSNorm (with_scale=False): weightless eager fp32 RMSNorm (embed_norm, qk_norm).
- Preserve HF attention forward (including qk_scale_factor=3.87 on Q only, NoPE layers where
  layer_rope_theta==0, full-width sigmoid gate_proj, and outer output_multiplier +
  final_logit_softcapping=20.0).
- Bridge Transformers' `is_local_attention` attribute to litert-torch's expected `is_sliding`
  and `layer_type` attributes on each attention module during export so GPU SDPA composites
  do not misclassify sliding-window layers as global attention.
- Force `externalize_embedder=True` and `export_vision_encoder=False` to avoid multimodal
  boolean index assignment in MuseGlimmerModel.forward when inputs_embeds is None.
"""

from __future__ import annotations

import contextlib
import dataclasses

import torch
import transformers
from litert_torch.generative.export_hf.model_ext import extension
from litert_torch.generative.layers import normalization


def _centered_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
  """HF parity: x * rsqrt(mean(x^2) + eps) * (1 + weight), computed in fp32."""
  dtype = hidden_states.dtype
  x = hidden_states.to(torch.float32)
  w = 1.0 + self.weight.to(torch.float32)
  y = normalization.rms_norm_with_hlfb(
      x,
      w,
      self.eps,
      torch.ones((w.shape[0],), dtype=torch.float32, device=x.device),
  )
  return y.to(dtype)


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
  """MuseGlimmerRMSNorm: weighted (final norm) vs weightless (embed_norm, qk_norm)."""
  dtype = hidden_states.dtype
  x = hidden_states.to(torch.float32)
  if self.with_scale:
    w = self.weight.to(torch.float32)
    y = normalization.rms_norm_with_hlfb(
        x,
        w,
        self.variance_epsilon,
        torch.ones((w.shape[0],), dtype=torch.float32, device=x.device),
    )
    return y.to(dtype)
  y = x * torch.pow(
      x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon, -0.5
  )
  return y.to(dtype)


@extension.register_model_extension()
class MuseGlimmerExtension(extension.ModelExtension):
  """ModelExtension for Muse Glimmer 1.5 text decoder export."""

  model_types = ("muse_glimmer", "muse_glimmer_text")
  is_causal_text_model = True

  def get_hf_model_cls(self, task, model_config, export_config):
    del task, export_config
    if getattr(model_config, "model_type", None) == "muse_glimmer":
      return transformers.AutoModelForImageTextToText
    return None

  def update_export_config(self, export_config, model_config):
    del model_config
    return dataclasses.replace(
        export_config,
        externalize_embedder=True,
        export_vision_encoder=False,
    )

  def get_export_defaults(self, config_dict, task=None, target="cpu_gpu"):
    del config_dict, task
    is_npu = str(target or "").startswith("npu")
    return extension.ExportDefaults(
        task=extension.ExportTask.TEXT_GENERATION,
        export_kwargs={
            "quantization_recipe": (
                "dynamic_wi8_afp32" if is_npu else "dynamic_wi4b32_afp32"
            ),
            "externalize_embedder": True,
            "export_vision_encoder": False,
            "litert_lm_llm_metadata_override": "none",
        },
    )

  @contextlib.contextmanager
  def patch_model(self, model, export_config):
    del export_config
    from transformers.models.muse_glimmer import modeling_muse_glimmer as m

    saved_forwards = []
    saved_attn_attrs = []
    try:
      saved_forwards.append((
          m.MuseGlimmerTextCenteredRMSNorm,
          m.MuseGlimmerTextCenteredRMSNorm.forward,
      ))
      m.MuseGlimmerTextCenteredRMSNorm.forward = _centered_rms_norm_forward

      saved_forwards.append((m.MuseGlimmerRMSNorm, m.MuseGlimmerRMSNorm.forward))
      m.MuseGlimmerRMSNorm.forward = _rms_norm_forward

      # Bridge Transformers' `is_local_attention` to litert-torch's `is_sliding` / `layer_type`
      # so GPU SDPA / runtime_bmm composites classify sliding vs global layers accurately.
      if model is not None:
        for module in model.modules():
          if isinstance(module, m.MuseGlimmerTextAttention):
            has_is_sliding = hasattr(module, "is_sliding")
            prev_is_sliding = getattr(module, "is_sliding", None)
            has_layer_type = hasattr(module, "layer_type")
            prev_layer_type = getattr(module, "layer_type", None)
            saved_attn_attrs.append((
                module,
                has_is_sliding,
                prev_is_sliding,
                has_layer_type,
                prev_layer_type,
            ))
            is_local = bool(getattr(module, "is_local_attention", False))
            module.is_sliding = is_local
            layer_types = getattr(
                getattr(module, "config", None), "layer_types", None
            )
            layer_idx = getattr(module, "layer_idx", None)
            if layer_types is not None and layer_idx is not None:
              module.layer_type = layer_types[layer_idx]
            else:
              module.layer_type = (
                  "sliding_attention" if is_local else "full_attention"
              )
      yield
    finally:
      for cls, fwd in reversed(saved_forwards):
        cls.forward = fwd
      for (
          module,
          has_is_sliding,
          prev_is_sliding,
          has_layer_type,
          prev_layer_type,
      ) in reversed(saved_attn_attrs):
        if has_is_sliding:
          module.is_sliding = prev_is_sliding
        elif hasattr(module, "is_sliding"):
          delattr(module, "is_sliding")
        if has_layer_type:
          module.layer_type = prev_layer_type
        elif hasattr(module, "layer_type"):
          delattr(module, "layer_type")
```
