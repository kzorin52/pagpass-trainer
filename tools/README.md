# tools/

Standalone utilities that use a trained checkpoint but are not part of the
training loop.

## strength_meter.py — neural password strength meter

Scores how guessable a password is, using the model's own probability. A
generative password model *is* a strength estimator: the more probable a
password is under the model, the sooner an attacker guesses it.

Two numbers are reported per password:

- **bits** = `-log2 P(password)` — model surprisal. Higher = stronger. Needs no
  calibration (instant).
- **guess number** — a Monte-Carlo estimate (Dell'Amico & Filippone, 2015) of how
  many guesses an optimal attacker *using this model* would need: "cracked at
  roughly the 10^N-th guess". Higher = stronger. Requires a one-time calibration
  sample from the model (cached to disk).

The password is tokenized exactly as in training — `⟨BOS⟩ pattern ⟨SEP⟩ chars
⟨EOS⟩`, where the pattern is the char-class run-length code (`L6 N4` …) — so the
score matches what the trainer saw.

### Run

```bash
# Score some passwords (first run builds + caches the calibration sample):
MODEL_DIR=./model/best-step CALIB_CACHE=calib.npy \
  sh tools/strength_meter.sh 123456 hunter2 'Tr0ub4dour&3'

# Interactive:
MODEL_DIR=./model/best-step CALIB_CACHE=calib.npy sh tools/strength_meter.sh

# From stdin:
cut -f1 leak.txt | MODEL_DIR=./model/best-step sh tools/strength_meter.sh -
```

### Comparing checkpoints (e.g. 62k vs 100k)

Give each checkpoint its **own** calibration cache — the guess-number scale is
model-specific:

```bash
MODEL_DIR=./model/best-step   CALIB_CACHE=calib_62k.npy  sh tools/strength_meter.sh <pw...>
MODEL_DIR=./model/best-100k   CALIB_CACHE=calib_100k.npy sh tools/strength_meter.sh <pw...>
```

**Requires a CUDA GPU** — a transformer forward on CPU is too slow to be useful.

### Knobs (env vars)

| Var | Default | Meaning |
|---|---|---|
| `MODEL_DIR` | `./model/best-step` | checkpoint to score with |
| `CALIB_CACHE` | (none) | `.npy` path to cache/reuse the calibration sample |
| `CALIB_SAMPLES` | 500000 | samples for the guess-number estimate (0 = bits only) |
| `CALIB_BATCH` | auto | per-step batch; `0`/unset auto-tunes to free VRAM with OOM backoff |
| `CALIB_BIN` | (none) | packed `*.val.bin` to **score** for calibration instead of generating (see below) |
| `GPUS` | all visible | GPUs to fan calibration across (`1` = single, `N` = that many) |
| `REBUILD_CALIB` | 0 | set `1` to recompute an existing cache |

### Multi-GPU & auto-batch

Calibration is embarrassingly parallel (independent samples, no communication),
so it **fans out across every visible GPU by default** — one process per GPU, each
computing a shard, results concatenated. Restrict with `GPUS=1` (or any N).

The batch size **auto-tunes to free VRAM** and backs off on OOM, so you don't have
to guess. Generation is limited by the KV cache (it picks a smaller batch); the
scoring path has no KV cache and runs much larger batches.

### Two ways to calibrate the guess number

| Method | How | What it estimates |
|---|---|---|
| **Sampling** (default) | generate passwords from the model | the exact "guesses an attacker *using this model* needs" — the gold standard |
| **Scoring** (`CALIB_BIN=…val.bin`) | score real passwords in one forward (no KV cache → bigger batches, faster) | the same quantity, re-anchored to real-world password frequency (small bias) |

Both feed the *same* estimator. The **bits are identical** either way, and — for a
fixed checkpoint — the guess number is a monotone function of a password's
probability, so **which passwords rank stronger is unchanged**. Only the absolute
`10^N` scale shifts slightly. When comparing two checkpoints, use the **same**
method (and same `CALIB_SAMPLES`) for both.

### Notes & limitations

- **Context width.** The model sees only 27 tokens, so passwords longer than
  ~22 characters are truncated (flagged `[truncated to model width]`) and their
  score reflects only the prefix.
- **Calibration ceiling.** The guess number is estimable only up to the rarest
  sampled password; stronger inputs report `>= 10^N (beyond calibration)`. Raise
  `CALIB_SAMPLES` to push the ceiling higher (cheap thanks to the cache).
- **Estimator sampling** is done at temperature 1.0 / top-p 1.0 (the model's true
  distribution) — required for the guess-number math to be unbiased.
