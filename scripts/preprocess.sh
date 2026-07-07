#!/usr/bin/env bash
set -euo pipefail

# Fastest path for a fresh dataset: raw passwords -> dedup/split -> packed uint8
# tokens in one native pass (no giant intermediate text file).
#
#   INPUT=./dataset/hashmob.txt sh scripts/preprocess.sh
#
# Produces <prefix>.train.bin, <prefix>.val.bin and <prefix>.meta.json. Train:
#   DATASET_PATH=./dataset/hashmob-cleaned-Train.train.bin sh scripts/train.sh
#
# Set KEEP_READY=1 if you also want the "*-ready.txt" text file (e.g. for the
# streaming path or pattern-weighted loss).

root_dir="$(cd "$(dirname "$0")/.." && pwd)"
dataset_name="${DATASET_NAME:-hashmob}"
input_path="${INPUT:-./dataset/${dataset_name}.txt}"
vocab_path="${VOCABFILE_PATH:-./tokenizer/vocab.json}"
out_prefix="${OUT_PREFIX:-./dataset/${dataset_name}-cleaned-Train}"
ratio="${RATIO:-0.8}"
input_size="${INPUT_SIZE:-27}"
val_rate="${VALIDATION_RATE:-0.005}"

if [ -x "${VENV_PATH:-.venv}/bin/python" ]; then
  py="${VENV_PATH:-.venv}/bin/python"
else
  py="${PYTHON_BIN:-python3}"
fi

"$py" -m pagpass_training.vocab --save_path "$vocab_path"

rust_bin="$root_dir/target/release/pagpass-preprocess"
if [ ! -x "$rust_bin" ]; then
  command -v cargo >/dev/null 2>&1 || {
    echo "error: cargo/Rust is required for preprocess.sh (raw -> tokens)." >&2
    echo "Install Rust or run scripts/pretokenize.sh on an existing ready.txt." >&2
    exit 1
  }
  echo "Building native preprocessor (cargo build --release)..."
  ( cd "$root_dir" && cargo build --release --bin pagpass-preprocess )
fi

args=(
  --dataset-name "$dataset_name"
  --input "$input_path"
  --ratio "$ratio"
  --tokens "${out_prefix}.train.bin"
  --vocab "$vocab_path"
  --input-size "$input_size"
  --val-rate "$val_rate"
)
[ "${KEEP_READY:-0}" = "1" ] || args+=(--no-ready-text)

echo "Preprocessing + tokenizing with native Rust: $rust_bin"
exec "$rust_bin" "${args[@]}"
