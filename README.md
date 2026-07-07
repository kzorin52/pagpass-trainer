# PagPass Trainer

Portable streaming trainer for PagPassGPT. This repository is intentionally small:
it contains only the training code, uv packaging, and launch scripts.

## Layout

```text
pagpass_training/          Python training package
scripts/setup.sh           create .venv and install deps with uv
scripts/train.sh           auto-tuned training launcher
dataset/                   put *-cleaned-Train-ready.txt here
model/                     created during training
log/                       created during training
tokenizer/vocab.json       generated automatically
```

## Setup

Install uv first if the container does not already have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

Create the venv and install dependencies:

```bash
sh scripts/setup.sh
```

By default this uses `uv.lock`, which currently resolves Python 3.11 Linux to:

```text
torch==2.12.1
transformers==5.13.0
numpy==2.4.6
safetensors==0.8.0
```

On a Vast.ai PyTorch image, use the image packages instead of the exact lock when
you want to avoid reinstalling a large PyTorch/CUDA stack:

```bash
SYSTEM_SITE_PACKAGES=1 USE_LOCK=0 sh scripts/setup.sh
```

If the image does not already have a CUDA-capable PyTorch, install PyTorch from a
specific wheel index first. This also bypasses the lock for the torch install:

```bash
TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 sh scripts/setup.sh
```

To ignore the lock and resolve the newest compatible packages at install time:

```bash
USE_LOCK=0 sh scripts/setup.sh
```

`requirements.lock` is exported from the same Python 3.11 resolution for tools
that cannot consume `uv.lock`.

The setup script prints `torch.cuda.is_available()` and the visible GPU name.

## Training

Copy the ready training file to:

```text
dataset/hashmob-cleaned-Train-ready.txt
```

Check auto-tuned settings without training:

```bash
DRY_RUN=1 sh scripts/train.sh
```

Start training:

```bash
sh scripts/train.sh
```

Common overrides:

```bash
AUTO_PROFILE=quality sh scripts/train.sh
AUTO_PROFILE=throughput sh scripts/train.sh
RESUME_FROM=./model/best-step sh scripts/train.sh
RESET_BEST_ON_RESUME=1 RESUME_FROM=./model/best-step sh scripts/train.sh
DATASET_PATH=/data/hashmob-cleaned-Train-ready.txt sh scripts/train.sh
```

Set `AUTO_TUNE=0` only when you want to control the full run manually.

## Push To A Public Repo

From this directory:

```bash
git init
git add .
git commit -m "Initial portable PagPass trainer"
git branch -M main
git remote add origin https://github.com/YOUR_USER/YOUR_REPO.git
git push -u origin main
```

The `.gitignore` excludes dataset, checkpoints, logs, tokenizer output, and `.venv`.
