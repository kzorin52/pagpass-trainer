#!/usr/bin/env bash
set -euo pipefail

python_version="${PYTHON_VERSION:-3.11}"
venv_path="${VENV_PATH:-.venv}"
venv_args=(--python "$python_version" "$venv_path")

if [ "${SYSTEM_SITE_PACKAGES:-0}" = "1" ]; then
  venv_args+=(--system-site-packages)
fi

uv venv "${venv_args[@]}"

if [ "${USE_LOCK:-1}" = "1" ] && [ -z "${TORCH_INDEX_URL:-}" ]; then
  UV_PROJECT_ENVIRONMENT="$venv_path" uv sync --locked --python "$venv_path/bin/python"
elif [ -n "${TORCH_INDEX_URL:-}" ]; then
  uv pip install --python "$venv_path/bin/python" --index-url "$TORCH_INDEX_URL" torch
  uv pip install --python "$venv_path/bin/python" -e .
else
  uv pip install --python "$venv_path/bin/python" -e .
fi

"$venv_path/bin/python" - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
    print("bf16:", torch.cuda.is_bf16_supported())
PY

# Build the native preprocessing/tokenization tools when Rust is available.
if [ "${BUILD_RUST:-1}" = "1" ] && command -v cargo >/dev/null 2>&1; then
  echo "Building native Rust tools (pagpass-preprocess, pagpass-tokenize)..."
  cargo build --release
else
  echo "Skipping Rust build (cargo not found or BUILD_RUST=0)."
fi
