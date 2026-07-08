#!/usr/bin/env bash
set -euo pipefail

# Neural password strength meter — thin wrapper around tools/strength_meter.py.
# Requires a CUDA GPU. Calibration fans out across all visible GPUs by default.
#
#   MODEL_DIR=./model/best-step sh tools/strength_meter.sh hunter2 'Tr0ub4dour&3'
#   MODEL_DIR=./model/best-step sh tools/strength_meter.sh            # interactive
#
# Comparing two checkpoints: give each its own CALIB_CACHE.
#   MODEL_DIR=./model/best-step  CALIB_CACHE=calib_a.npy  sh tools/strength_meter.sh <pw...>
#   MODEL_DIR=./model/other-step CALIB_CACHE=calib_b.npy  sh tools/strength_meter.sh <pw...>

root_dir="$(cd "$(dirname "$0")/.." && pwd)"
model_dir="${MODEL_DIR:-./model/best-step}"
vocab_path="${VOCABFILE_PATH:-./tokenizer/vocab.json}"

if [ -x "${VENV_PATH:-.venv}/bin/python" ]; then
  py="${VENV_PATH:-.venv}/bin/python"
else
  py="${PYTHON_BIN:-python3}"
fi

args=(--model_dir "$model_dir" --vocabfile_path "$vocab_path")
[ -n "${GPUS:-}" ]          && args+=(--gpus "$GPUS")
[ -n "${CALIB_SAMPLES:-}" ] && args+=(--calib_samples "$CALIB_SAMPLES")
[ -n "${CALIB_CACHE:-}" ]   && args+=(--calib_cache "$CALIB_CACHE")
[ -n "${CALIB_BATCH:-}" ]   && args+=(--calib_batch "$CALIB_BATCH")
[ -n "${CALIB_BIN:-}" ]     && args+=(--calib_bin "$CALIB_BIN")
[ "${REBUILD_CALIB:-0}" = "1" ] && args+=(--rebuild_calib)

exec "$py" "$root_dir/tools/strength_meter.py" "${args[@]}" "$@"
