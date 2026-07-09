#!/usr/bin/env bash
set -euo pipefail

# D&C-GEN: pattern-conditioned divide-and-conquer password generation.
# Fans out across all visible GPUs by default; leaf-sampling batch auto-tunes.
#
#   # Measure hit rate on the held-out set (the paper's headline metric):
#   MODEL_DIR=./model/best-step PATTERN_PATH=./patterns.txt \
#   EVAL_VAL_BIN=./dataset/hashmob-cleaned-Train.val.bin \
#   NUM_GUESSES=10000000 sh scripts/generate.sh
#
#   # Dump a guess list to disk:
#   MODEL_DIR=./model/best-step NUM_GUESSES=10000000 \
#   OUTPUT=./guesses sh scripts/generate.sh

root_dir="$(cd "$(dirname "$0")/.." && pwd)"

if [ -x "${VENV_PATH:-.venv}/bin/python" ]; then
  py="${VENV_PATH:-.venv}/bin/python"
else
  py="${PYTHON_BIN:-python3}"
fi

args=(--model_dir "${MODEL_DIR:-./model/best-step}"
      --vocabfile_path "${VOCABFILE_PATH:-./tokenizer/vocab.json}"
      --pattern_path "${PATTERN_PATH:-./patterns.txt}"
      --num_guesses "${NUM_GUESSES:-1000000}")

[ -n "${THRESHOLD:-}" ]     && args+=(--threshold "$THRESHOLD")
[ -n "${BATCH_SIZE:-}" ]    && args+=(--batch_size "$BATCH_SIZE")
[ -n "${MAX_FRONTIER:-}" ]  && args+=(--max_frontier "$MAX_FRONTIER")
[ -n "${COMPILE:-}" ]       && args+=(--compile)
[ -n "${TEMPERATURE:-}" ]   && args+=(--temperature "$TEMPERATURE")
[ -n "${GPUS:-}" ]          && args+=(--gpus "$GPUS")
[ -n "${PRECISION:-}" ]     && args+=(--precision "$PRECISION")
[ -n "${MAX_PATTERNS:-}" ]  && args+=(--max_patterns "$MAX_PATTERNS")
[ -n "${MIN_LENGTH:-}" ]    && args+=(--min_length "$MIN_LENGTH")
[ -n "${MAX_LENGTH:-}" ]    && args+=(--max_length "$MAX_LENGTH")
[ -n "${MAX_BYTES:-}" ]     && args+=(--max_bytes "$MAX_BYTES")
[ -n "${OUTPUT:-}" ]        && args+=(--output "$OUTPUT")
[ -n "${EVAL_VAL_BIN:-}" ]  && args+=(--eval_val_bin "$EVAL_VAL_BIN")
[ -n "${INPUT_SIZE:-}" ]    && args+=(--input_size "$INPUT_SIZE")

cd "$root_dir"
exec "$py" -m pagpass_training.generate "${args[@]}"
