#!/usr/bin/env bash
set -euo pipefail

# Summarize a saved checkpoint (geometry, params, training state), with an
# optional guess-coverage probe.
#
#   MODEL_DIR=./model/best-step sh scripts/report.sh
#   MODEL_DIR=./model/best-step VAL_BIN=./dataset/hashmob-cleaned-Train.val.bin sh scripts/report.sh

root_dir="$(cd "$(dirname "$0")/.." && pwd)"
model_dir="${MODEL_DIR:-./model/best-step}"
vocab_path="${VOCABFILE_PATH:-./tokenizer/vocab.json}"

if [ -x "${VENV_PATH:-.venv}/bin/python" ]; then
  py="${VENV_PATH:-.venv}/bin/python"
else
  py="${PYTHON_BIN:-python3}"
fi

args=(--model_dir "$model_dir" --vocabfile_path "$vocab_path")
if [ -n "${VAL_BIN:-}" ]; then
  args+=(--val_bin "$VAL_BIN")
  [ -n "${GUESS_SAMPLES:-}" ] && args+=(--guess_samples "$GUESS_SAMPLES")
fi

exec "$py" -m pagpass_training.report "${args[@]}"
