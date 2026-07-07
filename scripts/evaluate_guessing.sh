#!/usr/bin/env bash
set -euo pipefail

# Task-native evaluation: sample passwords from a trained model and measure how
# much of a held-out set they cover.
#
#   MODEL_DIR=./model/best-step \
#   VAL_BIN=./dataset/hashmob-cleaned-Train.val.bin \
#   NUM_SAMPLES=10000000 sh scripts/evaluate_guessing.sh
#
# Reports coverage at several guess-count thresholds (default 1e6/1e7/1e8).

root_dir="$(cd "$(dirname "$0")/.." && pwd)"
model_dir="${MODEL_DIR:-./model/best-step}"
val_bin="${VAL_BIN:-./dataset/hashmob-cleaned-Train.val.bin}"
vocab_path="${VOCABFILE_PATH:-./tokenizer/vocab.json}"

if [ -x "${VENV_PATH:-.venv}/bin/python" ]; then
  py="${VENV_PATH:-.venv}/bin/python"
else
  py="${PYTHON_BIN:-python3}"
fi

args=(
  --model_dir "$model_dir"
  --val_bin "$val_bin"
  --vocabfile_path "$vocab_path"
  --num_samples "${NUM_SAMPLES:-1000000}"
  --batch_size "${GUESS_BATCH_SIZE:-4096}"
  --temperature "${GUESS_TEMPERATURE:-1.0}"
  --top_p "${GUESS_TOP_P:-1.0}"
  --thresholds "${THRESHOLDS:-1000000,10000000,100000000}"
)
[ -n "${TEST_MAX_ROWS:-}" ] && args+=(--test_max_rows "$TEST_MAX_ROWS")
[ -n "${PRECISION:-}" ] && args+=(--precision "$PRECISION")

exec "$py" -m pagpass_training.evaluate_guessing "${args[@]}"
