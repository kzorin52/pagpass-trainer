# Container image for training PagPassGPT on vast.ai (single- or multi-GPU).
#
# Training-only: tokenization is done ahead-of-time on the host with the native
# Rust tools (scripts/preprocess.sh or scripts/pretokenize.sh). This image never
# builds or ships Rust — it just memory-maps the packed .bin you mount in.
#
# The base already ships a CUDA-matched PyTorch, so we install only the
# remaining Python dependencies and never touch torch (which would otherwise
# risk pulling a CPU-only wheel). Override the base to match your CUDA driver:
#
#   docker build -t pagpass-trainer \
#     --build-arg BASE_IMAGE=pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime .
#
# Run (mount your dataset and an output volume):
#
#   docker run --gpus all --ipc=host --rm \
#     -v /host/dataset:/workspace/pagpass-trainer/dataset \
#     -v /host/out:/workspace/pagpass-trainer/model \
#     pagpass-trainer
#
# `--ipc=host` (or `--shm-size=1g`) is important: DataLoader workers use shared
# memory and the default 64MB container limit will crash multi-worker loading.

ARG BASE_IMAGE=pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
    NCCL_ASYNC_ERROR_HANDLING=1

WORKDIR /workspace/pagpass-trainer

# Install non-torch dependencies with uv, reusing the base image's torch.
RUN pip install --no-cache-dir uv
COPY pyproject.toml README.md ./
RUN uv pip install --system --no-cache "numpy>=2.0,<3" "safetensors>=0.6,<1" "transformers>=5.0,<6"

# Install the package itself without deps so torch is never re-resolved.
COPY pagpass_training ./pagpass_training
COPY scripts ./scripts
COPY train_streaming.py ./
RUN uv pip install --system --no-cache --no-deps -e .

# Dataset / outputs are expected as mounted volumes.
VOLUME ["/workspace/pagpass-trainer/dataset", "/workspace/pagpass-trainer/model", "/workspace/pagpass-trainer/log"]

# Default: auto-detect GPUs and train. Override CMD for pretokenize, dry runs,
# etc.  e.g.  docker run ... pagpass-trainer bash scripts/pretokenize.sh
CMD ["bash", "scripts/train.sh"]
