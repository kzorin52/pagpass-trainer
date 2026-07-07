# PagPass Trainer

Portable, multi-GPU streaming trainer for PagPassGPT, tuned for containerized
GPU hosts such as Vast.ai. It auto-detects hardware, scales across every visible
GPU with DDP, and offers a zero-Python-overhead packed data path for maximum
throughput.

## Layout

```text
pagpass_training/          Python training package
  distributed.py           torchrun / DDP setup + collectives
  autotune.py              hardware- and world-size-aware defaults
  data.py                  streaming + memory-mapped packed datasets
  pretokenize.py           ready.txt -> packed .bin (Python fallback)
src/                       native Rust tools (shared lib + two binaries)
  bin/pagpass-preprocess   raw -> dedup/split -> packed tokens (one pass)
  bin/pagpass-tokenize     existing ready.txt -> packed tokens
scripts/setup.sh           create .venv, install deps, build Rust tools
scripts/preprocess.sh      raw passwords -> packed .bin (fastest, native)
scripts/pretokenize.sh     existing ready.txt -> packed .bin (native)
scripts/train.sh           multi-GPU aware training launcher
Dockerfile                 Vast.ai / CUDA container image
dataset/                   put *-cleaned-Train-ready.txt (or *.bin) here
model/  log/               created during training
tokenizer/vocab.json       generated automatically
```

## Setup

Install uv if the container does not already have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

Create the venv and install dependencies:

```bash
sh scripts/setup.sh
```

On a Vast.ai PyTorch image, reuse the image's CUDA PyTorch instead of
reinstalling the whole stack:

```bash
SYSTEM_SITE_PACKAGES=1 USE_LOCK=0 sh scripts/setup.sh
```

If the image has no CUDA PyTorch, install from a specific wheel index first:

```bash
TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 sh scripts/setup.sh
```

The setup script prints `torch.cuda.is_available()` and the visible GPU name.

## Training

Copy the ready training file to `dataset/hashmob-cleaned-Train-ready.txt`, then:

```bash
# Inspect the auto-tuned settings without training:
DRY_RUN=1 sh scripts/train.sh

# Train (auto-detects and uses every visible GPU):
sh scripts/train.sh
```

`scripts/train.sh` counts the visible GPUs and, when there is more than one,
launches the trainer under `torchrun` so each GPU drives its own DDP rank. With
a single GPU it runs in-process. Nothing else changes — the same overrides work
in both modes.

Common overrides:

```bash
AUTO_PROFILE=quality sh scripts/train.sh
AUTO_PROFILE=throughput sh scripts/train.sh
NPROC=4 sh scripts/train.sh                         # force 4 ranks
CUDA_VISIBLE_DEVICES=0,1 sh scripts/train.sh        # restrict to 2 GPUs
COMPILE_MODEL=0 sh scripts/train.sh                 # disable torch.compile
RESUME_FROM=./model/best-step sh scripts/train.sh
DATASET_PATH=/data/hashmob-cleaned-Train-ready.txt sh scripts/train.sh
```

Set `AUTO_TUNE=0` only when you want to control the full run manually.

### What auto-tune does across GPUs

The effective batch size is a **global** target. On an N-GPU node each rank
contributes `batch_size` samples per optimizer step, so gradient accumulation,
DataLoader worker counts, and the host-RAM shuffle buffer are all divided by the
world size to keep the global batch on target without oversubscribing CPU/RAM.
`DRY_RUN=1` prints `per_rank_batch_size`, `world_size`, and the resulting
`effective_batch_size`.

### Speed defaults

For this short-sequence / large-batch regime the dominant cost is kernel-launch
overhead, so the trainer enables the things that matter most here:

- `torch.compile` (CUDA-graph capture) — **on by default on CUDA**; the biggest
  single win. Disable with `COMPILE_MODEL=0` if a stack has compile issues.
- SDPA attention, TF32 matmuls, `cudnn.benchmark`, fixed batch shapes
  (`drop_last`) so a single compiled graph is reused.
- bf16 autocast (fp16 + GradScaler when bf16 is unsupported), fused AdamW.
- `no_sync` gradient accumulation so DDP all-reduces only fire on real steps.

## Fast path: packed memory-mapped dataset (recommended)

Training normally tokenizes every row in Python inside the DataLoader. Doing it
once, ahead of time, into a fixed-width `uint8` matrix removes that work from the
hot path entirely — training then memory-maps the file and reads it with no
Python cost. This is the recommended path for multi-GPU runs (it also guarantees
perfectly balanced per-rank shards, so DDP never stalls at an epoch boundary).

Tokenization is done by the **native Rust tools**, not Python — a 40GB file is
not something you want to run through a Python loop, and this task is a trivial
integer table-lookup that is I/O-bound, so a GPU would not help. There are two
entry points, both producing byte-identical output:

```bash
# A) Fresh raw dataset: raw -> dedup/split -> packed tokens in one native pass
#    (skips writing a giant intermediate text file):
INPUT=./dataset/hashmob.txt sh scripts/preprocess.sh

# B) You already have a *-ready.txt and only want to tokenize it:
READY_PATH=./dataset/hashmob-cleaned-Train-ready.txt sh scripts/pretokenize.sh

# Then train from the packed file (point at the .train.bin):
DATASET_PATH=./dataset/hashmob-cleaned-Train.train.bin sh scripts/train.sh
```

Both scripts build the Rust binaries on first use if needed (`cargo build
--release`) and only fall back to the slower Python tokenizer when cargo is
absent. You can also call the binaries directly:

```bash
target/release/pagpass-tokenize --ready ready.txt --vocab tokenizer/vocab.json \
  --tokens dataset/hashmob-cleaned-Train.train.bin --val-rate 0.005
```

The packed split reproduces the streaming trainer's validation split exactly
(same CRC-32 rule). Pattern-weighted loss is only available on the text path; it
is ignored (with a warning) when training from `.bin`.

## Vast.ai container

The image is **training-only** — tokenize ahead-of-time on the host (or any prep
box) with the Rust tools, then mount the resulting `.bin` files. The image
contains no Rust and never tokenizes at run time.

```bash
# Build (override the base to match your CUDA driver if needed):
docker build -t pagpass-trainer \
  --build-arg BASE_IMAGE=pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime .

# Run on all GPUs. --ipc=host is required so DataLoader shared memory is not
# capped at the 64MB container default.
docker run --gpus all --ipc=host --rm \
  -v /host/dataset:/workspace/pagpass-trainer/dataset \
  -v /host/out:/workspace/pagpass-trainer/model \
  -e AUTO_PROFILE=throughput \
  pagpass-trainer
```

Override `CMD` to run other steps, e.g. build the packed dataset:

```bash
docker run --gpus all --ipc=host --rm \
  -v /host/dataset:/workspace/pagpass-trainer/dataset \
  pagpass-trainer bash scripts/pretokenize.sh
```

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

The `.gitignore` excludes dataset, checkpoints, logs, tokenizer output, and
`.venv`.
