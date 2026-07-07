#!/usr/bin/env bash
set -euo pipefail

# Tokenize an existing "*-ready.txt" into packed uint8 .bin shards.
#
# Prefers the native Rust tokenizer (fast, multi-GB friendly) and falls back to
# the Python tokenizer only when Rust/cargo is unavailable. Both produce
# byte-identical output.
#
#   READY_PATH=./dataset/hashmob-cleaned-Train-ready.txt sh scripts/pretokenize.sh
#
# Then train from the packed file:
#   DATASET_PATH=./dataset/hashmob-cleaned-Train.train.bin sh scripts/train.sh

root_dir="$(cd "$(dirname "$0")/.." && pwd)"
dataset_name="${DATASET_NAME:-hashmob}"
ready_path="${READY_PATH:-./dataset/${dataset_name}-cleaned-Train-ready.txt}"
vocab_path="${VOCABFILE_PATH:-./tokenizer/vocab.json}"
out_prefix="${OUT_PREFIX:-./dataset/${dataset_name}-cleaned-Train}"
input_size="${INPUT_SIZE:-27}"
val_rate="${VALIDATION_RATE:-0.005}"

if [ -x "${VENV_PATH:-.venv}/bin/python" ]; then
  py="${VENV_PATH:-.venv}/bin/python"
else
  py="${PYTHON_BIN:-python3}"
fi

# Vocabulary must exist for either backend.
"$py" -m pagpass_training.vocab --save_path "$vocab_path"

rust_bin="$root_dir/target/release/pagpass-tokenize"
if [ ! -x "$rust_bin" ] && command -v cargo >/dev/null 2>&1; then
  echo "Building native tokenizer (cargo build --release)..."
  ( cd "$root_dir" && cargo build --release --bin pagpass-tokenize ) || true
fi

if [ -x "$rust_bin" ]; then
  echo "Tokenizing with native Rust: $rust_bin"
  exec "$rust_bin" \
    --ready "$ready_path" \
    --vocab "$vocab_path" \
    --tokens "${out_prefix}.train.bin" \
    --input-size "$input_size" \
    --val-rate "$val_rate"
else
  echo "cargo not found; falling back to the (slower) Python tokenizer."
  args=(--ready_path "$ready_path" --vocabfile_path "$vocab_path" --out_prefix "$out_prefix"
        --input_size "$input_size" --validation_rate "$val_rate")
  [ -n "${PRETOKENIZE_WORKERS:-}" ] && args+=(--workers "$PRETOKENIZE_WORKERS")
  exec "$py" -m pagpass_training.pretokenize "${args[@]}"
fi
