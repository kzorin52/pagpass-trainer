# PagPass Trainer

Portable, multi-GPU streaming trainer for character-level password models, tuned
for containerized GPU hosts such as Vast.ai. It auto-detects hardware, scales
across every visible GPU with DDP, and offers a zero-Python-overhead packed data
path for maximum throughput.

**Architecture (fresh start):** a modern decoder-only transformer — **Qwen3** by
default (RoPE, RMSNorm, SwiGLU, per-head QK-norm), trained with the **Muon**
optimizer on the hidden weight matrices and a **WSD** (warmup-stable-decay) LR
schedule. This branch does **not** support the old GPT-2 checkpoints; it is a
clean re-architecture. See `ROADMAP.md` for the rationale and the full list of
changes.

## Layout

```text
pagpass_training/          Python training package
  distributed.py           torchrun / DDP setup + collectives
  autotune.py              hardware- and world-size-aware defaults
  modeling.py              modern config/model, loss (+z-loss), LR schedule
  optim.py                 Muon optimizer + CombinedOptimizer (Muon+AdamW)
  data.py                  streaming + memory-mapped packed datasets
  evaluate_guessing.py     task-native guess-coverage evaluation
  report.py                summarize a checkpoint (geometry/params/state)
  pretokenize.py           ready.txt -> packed .bin (Python fallback)
src/                       native Rust tools (shared lib + two binaries)
  bin/pagpass-preprocess   raw -> dedup/split -> packed tokens (one pass)
  bin/pagpass-tokenize     existing ready.txt -> packed tokens
scripts/setup.sh           create .venv, install deps, build Rust tools
scripts/preprocess.sh      raw passwords -> packed .bin (fastest, native)
scripts/pretokenize.sh     existing ready.txt -> packed .bin (native)
scripts/train.sh           multi-GPU aware training launcher
scripts/evaluate_guessing.sh   sample the model, measure guess coverage
scripts/report.sh          print a checkpoint summary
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

### Architecture, optimizer & schedule

The defaults are the modern stack; every piece is flag-gated.

- **Model:** `ARCH=qwen3` (default) gives RoPE + RMSNorm + SwiGLU + QK-norm.
  `ARCH=llama` is the same minus QK-norm. Size with `EMBED_SIZE`/`LAYER_NUM`/
  `HEAD_NUM` (head_dim is kept at 64), `KV_HEAD_NUM` for GQA, `INTERMEDIATE_SIZE`
  for the FFN width. Embeddings are untied and dropout is 0 (we are underfit).
- **Optimizer:** `OPTIMIZER=muon` (default) runs Muon on the transformer's hidden
  weight matrices and AdamW on embeddings / LM head / norms. `MUON_LR=0.02`
  drives the Muon group; `LEARNING_RATE=6e-4` drives the AdamW group. Both follow
  the same schedule. `OPTIMIZER=adamw` falls back to a single AdamW.
- **Schedule:** `LR_SCHEDULER=wsd` (default) warms up, holds a stable high LR,
  then decays over the final `LR_DECAY_FRAC` (0.2). `cosine` and `constant`
  remain available. Extending a run is cheap — raise `MAX_STEPS` and the stable
  phase just gets longer.
- **Loss:** pure cross-entropy plus a small `Z_LOSS_COEF=1e-4` (log-partition
  penalty for bf16 stability). `LOGIT_SOFTCAP` and `LABEL_SMOOTHING` are off.

### Speed defaults

For this short-sequence / large-batch regime the dominant cost is kernel-launch
overhead, so the trainer enables the things that matter most here:

- `torch.compile` — **on by default on CUDA** (`COMPILE_MODE=default`, a big
  win); disable with `COMPILE_MODEL=0` if a stack has compile issues.
  `COMPILE_MODE=reduce-overhead` (CUDA graphs) can be faster but reuses static
  output buffers and can error on this train/eval loop — opt in only if it works
  for your stack.
- SDPA attention, TF32 matmuls, `cudnn.benchmark`, fixed batch shapes
  (`drop_last`) so a single compiled graph is reused.
- bf16 autocast, fused AdamW. (Muon runs in bf16/fp32; an fp16 request is
  auto-promoted to bf16 since Muon skips the fp16 GradScaler.)
- `no_sync` gradient accumulation so DDP all-reduces only fire on real steps.

Every log line reports true CE, z-loss, grad-norm and tokens/sec:

```text
epoch=1 step=5000 loss=2.19 ce=2.19 zloss=6.3e+01 lr=0.00056 gnorm=0.41 tok/s=1.2e+06
```

### Task-native evaluation (guess coverage)

Cross-entropy is a proxy; what matters is how many held-out passwords the model
actually recovers. Sample from a checkpoint and measure coverage:

```bash
MODEL_DIR=./model/best-step \
VAL_BIN=./dataset/hashmob-cleaned-Train.val.bin \
NUM_SAMPLES=10000000 sh scripts/evaluate_guessing.sh
```

It generates passwords, deduplicates, and reports coverage at 1e6 / 1e7 / 1e8
guesses. To track it *during* training (rank-0, small budget), add
`EVAL_GUESSING=1` (tune with `GUESS_SAMPLES`, `GUESS_BATCH_SIZE`). This is
**unconditional** sampling (the model chooses the pattern too).

### D&C-GEN: pattern-conditioned generation (attack-scale inference)

`pagpass_training/generate.py` (via `scripts/generate.sh`) is the paper's
high-yield inference method. Instead of free-sampling, it gives each char-class
pattern (`L6 N2` …) a slice of the guess budget proportional to its real-world
frequency (`patterns.txt`), then *divides and conquers* within each pattern:
query the model for the next character (masked to the pattern's class at that
position), split the budget across candidates by probability, and recurse —
free-sampling only once a subtree's budget drops below `BATCH_SIZE`.

```bash
# Measure hit rate on the held-out set:
MODEL_DIR=./model/best-step PATTERN_PATH=./patterns.txt \
EVAL_VAL_BIN=./dataset/hashmob-cleaned-Train.val.bin \
NUM_GUESSES=100000000 sh scripts/generate.sh

# Or dump a guess list:
MODEL_DIR=./model/best-step NUM_GUESSES=100000000 OUTPUT=./guesses sh scripts/generate.sh

# Build a length-filtered wordlist of a target size (e.g. ~15 GB, 8+ chars):
MODEL_DIR=./model/best-step OUTPUT=./wordlist \
MIN_LENGTH=8 NUM_GUESSES=2000000000 MAX_BYTES=15000000000 sh scripts/generate.sh
```

`MIN_LENGTH`/`MAX_LENGTH` keep only patterns of that character length (filtered up
front, so nothing short is generated); `MAX_BYTES` stops each GPU once its share of
the target size is written. The output `dcgen_guesses.txt` is already unique (no
`sort -u` needed) and — because patterns are processed most-frequent first — the
most probable passwords land at the top.

Fans out across all visible GPUs; leaf-sampling batch auto-tunes to VRAM. Because
a password's pattern is a deterministic function of the password, different
patterns never collide, so unique-guess counting is exact and hit-rate tracking
is memory-light.

**When it helps.** D&C-GEN pays off at *large* budgets (1e8–1e10): there the
pattern threshold (`THRESHOLD`, default 100 guesses) drops almost none of the
pattern mass, and — unlike unconditional sampling, which wastes an exploding
fraction of a big budget re-drawing likely passwords — it yields ~N *unique*
guesses by construction. At small budgets (≤1e6) on a deduplicated corpus,
unconditional sampling barely duplicates and covers the pattern tail for free, so
the two are within noise; prefer plain `evaluate_guessing.sh` there.

### Password strength meter (`tools/`)

Score how guessable a password is with a trained checkpoint — the model's own
probability is the strength signal (bits + a Monte-Carlo guess number):

```bash
MODEL_DIR=./model/best-step CALIB_CACHE=calib.npy \
  sh tools/strength_meter.sh 123456 hunter2 'Tr0ub4dour&3'
```

See `tools/README.md` for details (interactive mode, comparing checkpoints,
calibration knobs, the 22-char context limit).

### Inspecting a checkpoint

```bash
MODEL_DIR=./model/best-step sh scripts/report.sh
# add VAL_BIN=... for a quick guess-coverage probe
```

Prints geometry, parameter counts (total / non-embedding), a 6·N FLOPs/token
estimate, and the saved training state (step, best eval, effective batch, …).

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
