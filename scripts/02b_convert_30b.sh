#!/usr/bin/env bash
# Phase 2b: Convert full 52-layer Muse-Glimmer-1.5-30B (text decoder) to .litertlm
# Usage: ./02b_convert_30b.sh <MODEL_DIR> <OUT_DIR> [QUANT_RECIPE] [CACHE_LEN]
set -euo pipefail

MODEL_DIR="${1:?MODEL_DIR required}"
OUT_DIR="${2:?OUT_DIR required}"
QUANT="${3:-dynamic_wi4b32_afp32}"
CACHE_LEN="${4:-8192}"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DEFAULT_PY="$HOME/venvs/convert/bin/python"
[[ -x "$REPO_DIR/.venv_convert/bin/python" ]] && DEFAULT_PY="$REPO_DIR/.venv_convert/bin/python"
DEFAULT_LM="$HOME/venvs/runtime/bin/litert-lm"
[[ -x "$REPO_DIR/.venv_rt/bin/litert-lm" ]] && DEFAULT_LM="$REPO_DIR/.venv_rt/bin/litert-lm"
PY="${CONVERT_PYTHON:-$DEFAULT_PY}"
LM_CLI="${LITERT_LM_CLI:-$DEFAULT_LM}"

echo "=== Dry-run ExportPlan ==="
"$PY" -m litert_torch.generative.export_hf.export_main \
  --model="$MODEL_DIR" \
  --extension_modules="$REPO_DIR/src/muse_glimmer_extension.py" \
  --task=text_generation --target=cpu_gpu \
  --use_v2=True --delete_in_memory_params=True \
  --model_dtype=float32 \
  --quantization_recipe="$QUANT" \
  --apply_gpu_composites=True \
  --externalize_embedder=True --externalize_weights=True \
  --export_vision_encoder=False \
  --prefill_lengths="[128,1024]" --cache_length="$CACHE_LEN" \
  --llm_metadata_max_num_tokens_override="$CACHE_LEN" \
  --litert_lm_llm_metadata_override=none \
  --use_jinja_template=False \
  --bundle_litert_lm=True --keep_temporary_files=True \
  --sampler_top_k=64 --sampler_top_p=0.95 --sampler_temperature=1.0 \
  --dry_run=True

echo "=== Starting Full 30B Conversion ($QUANT, cache=$CACHE_LEN) ==="
rm -rf "$OUT_DIR"
mkdir -p "$(dirname "$OUT_DIR")"

/usr/bin/time -v "$PY" -m litert_torch.generative.export_hf.export_main \
  --model="$MODEL_DIR" \
  --output_dir="$OUT_DIR" \
  --extension_modules="$REPO_DIR/src/muse_glimmer_extension.py" \
  --task=text_generation --target=cpu_gpu \
  --use_v2=True --delete_in_memory_params=True \
  --model_dtype=float32 \
  --quantization_recipe="$QUANT" \
  --apply_gpu_composites=True \
  --externalize_embedder=True --externalize_weights=True \
  --export_vision_encoder=False \
  --prefill_lengths="[128,1024]" --cache_length="$CACHE_LEN" \
  --llm_metadata_max_num_tokens_override="$CACHE_LEN" \
  --litert_lm_llm_metadata_override=none \
  --use_jinja_template=False \
  --bundle_litert_lm=True --keep_temporary_files=True \
  --sampler_top_k=64 --sampler_top_p=0.95 --sampler_temperature=1.0

echo "=== Output Files ==="
ls -lh "$OUT_DIR"
if [[ -f "$OUT_DIR/model.litertlm" ]]; then
  echo "=== litert-lm describe ==="
  "$LM_CLI" describe "$OUT_DIR/model.litertlm"
fi
