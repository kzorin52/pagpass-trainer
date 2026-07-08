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

### Knobs (env vars)

| Var | Default | Meaning |
|---|---|---|
| `MODEL_DIR` | `./model/best-step` | checkpoint to score with |
| `CALIB_CACHE` | (none) | `.npy` path to cache/reuse the calibration sample |
| `CALIB_SAMPLES` | 50000 | samples for the guess-number estimate (0 = bits only) |
| `CALIB_BATCH` | 4096 | batch size for calibration |
| `CALIB_BIN` | (none) | packed `*.val.bin` to **score** for calibration instead of generating — much faster on CPU (see below) |
| `DEVICE` | auto | `cuda` or `cpu` (use `cpu` to avoid contending with a running training job) |
| `THREADS` | (torch default) | CPU threads for scoring |
| `REBUILD_CALIB` | 0 | set `1` to recompute an existing cache |

### Two ways to calibrate the guess number

| Method | How | Speed | What it estimates |
|---|---|---|---|
| **Sampling** (default) | generate passwords from the model | slow on CPU (autoregressive) | the exact "guesses an attacker *using this model* needs" — the gold standard |
| **Scoring** (`CALIB_BIN=…val.bin`) | score real passwords in one parallel forward | fast (CPU-friendly) | the same quantity, re-anchored to real-world password frequency (small bias) |

Both feed the *same* estimator. The **bits are identical** either way, and — for a
fixed checkpoint — the guess number is a monotone function of a password's
probability, so **which passwords rank stronger is unchanged**. Only the absolute
`10^N` scale shifts slightly. Use scoring for fast/interactive/CPU work; use
sampling on GPU for a definitive benchmark. When comparing two checkpoints, use
the **same** method for both.

### Notes & limitations

- **Context width.** The model sees only 27 tokens, so passwords longer than
  ~22 characters are truncated (flagged `[truncated to model width]`) and their
  score reflects only the prefix.
- **Calibration ceiling.** The guess number is estimable only up to the rarest
  sampled password; stronger inputs report `>= 10^N (beyond calibration)`. Raise
  `CALIB_SAMPLES` to push the ceiling higher.
- **GPU contention.** Building the calibration samples from the model runs on the
  GPU; while a training job is using the card, either pass `DEVICE=cpu` (slower)
  or accept brief contention. Copy the checkpoint dir first if you want to avoid
  racing an in-progress checkpoint save.
- **Estimator sampling** is done at temperature 1.0 / top-p 1.0 (the model's true
  distribution) — required for the guess-number math to be unbiased.
