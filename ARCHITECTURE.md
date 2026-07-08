# PagPass Trainer — Architecture

A portable, single-file-launchable trainer for character-level password models.
It streams a pre-tokenized corpus, trains a modern decoder-only transformer with
the Muon optimizer, scales across GPUs with DDP, and evaluates on both
cross-entropy and a task-native guess-coverage metric.

This document describes the code as it exists on branch
`feat/modern-arch-muon-fresh`. It is a clean re-architecture: there is **no**
GPT-2 path and **no** compatibility with the old learned-positional checkpoints.

---

## 1. Design goals

- **Throughput on a short-sequence / large-batch regime.** Sequences are only 27
  tokens, so per-step cost is dominated by kernel-launch overhead and the MLP/
  embedding matmuls, not attention. The design leans on `torch.compile`, fixed
  batch shapes, bf16, and a zero-Python-overhead data path.
- **Capacity + optimization, not regularization.** The model underfits this
  corpus, so the defaults maximize effective learning: a modern architecture,
  Muon, a warmup-stable-decay schedule, no dropout, no label smoothing.
- **Portability.** One `pip`/`uv` install, one launch script that behaves
  identically on 1 GPU or N GPUs, and a training-only container image.
- **Honest evaluation.** Cross-entropy is a proxy; the trainer can also measure
  how many held-out passwords the model actually recovers.

---

## 2. Module map

```text
train_streaming.py            thin entry point -> pagpass_training.cli:main
pagpass_training/
  cli.py            argument parsing; all knobs default to None so autotune can fill them
  trainer.py        the training/eval loop, DDP orchestration, logging, checkpoint cadence
  modeling.py       config, model build, loss, LR schedule, optimizer construction
  optim.py          Muon optimizer + CombinedOptimizer (Muon + AdamW as one)
  autotune.py       hardware detection + world-size-aware defaults (arch, batch, LR, ...)
  data.py           packed-memmap and streaming-text datasets, collators, sharding
  distributed.py    torchrun setup + collective helpers (barrier, reductions, liveness)
  checkpointing.py  save/load full training state, best tracking, checkpoint rotation
  evaluate_guessing.py  sample passwords, decode, measure coverage of a held-out set
  report.py         summarize a checkpoint (geometry, params, training state)
  tokenizer.py      StreamingCharTokenizer (vocab load, byte-level encode)
  vocab.py          build the fixed char/pattern vocabulary (135 tokens)
  pretokenize.py    Python fallback ready.txt -> packed .bin
src/                native Rust preprocessing/tokenization (AOT, host-only)
scripts/            setup / preprocess / train / evaluate / report launchers
```

---

## 3. Vocabulary and sequence format

`vocab.py` builds a fixed **135-token** vocabulary (`tokenizer/vocab.json`):

| Range | Tokens | Count |
|---|---|---|
| Specials | `<BOS>=0 <SEP>=1 <EOS>=2 <UNK>=3 <PAD>=4` | 5 |
| Pattern run-lengths | `N12..N1`, `L12..L1`, `S12..S1` (Number/Letter/Special × length) | 36 |
| Characters | digits, upper/lower letters, punctuation | 94 |

Each training row is a password encoded as a **pattern-then-plaintext** sequence:

```text
<BOS>  L6 N4  <SEP>  D r a g o n 2 0 0 1  <EOS>
```

`L6 N4` is the run-length "pattern" (6 letters then 4 digits); after `<SEP>` come
the literal characters. Rows are padded with `<PAD>` to a fixed width of
**27** tokens (`input_size`). This width is the max: a length-12 password with a
maximal pattern plus BOS/SEP/EOS fills all 27 slots.

`StreamingCharTokenizer.encode_bytes(raw_line, max_len)` implements the encoding
used by both the Python path and the Rust preprocessors (byte-identical output).

---

## 4. Data pipeline (`data.py`)

Two dataset backends share one collator contract. `make_loader(...)` selects the
backend by file extension and returns a `DataLoader`.

### 4.1 Packed memmap dataset (recommended) — `PackedTokenDataset`

The corpus is a single `uint8` matrix of shape `[n_rows, 27]`, memory-mapped with
`np.memmap`. There is **zero Python tokenization on the hot path**: the collator
just stacks rows and derives masks/labels with vectorized tensor ops.

- **Rank sharding:** each DDP rank owns an equal, contiguous block of
  `n_rows // world_size` rows. Equal per-rank counts guarantee identical step
  counts, so DDP never stalls at an epoch boundary.
- **Worker striding:** within a rank, `num_workers` DataLoader workers stride
  over the rank's block (`arange(start+worker_id, end, num_workers)`).
- **Shuffle:** per-epoch RNG seeded by `random_seed + epoch*1_000_003 + global_id`
  shuffles the index list; the memmap makes random row access cheap.

`PackedCollator` builds the batch:

```python
input_ids      = torch.from_numpy(np.stack(rows)).long()
attention_mask = (input_ids != pad_token_id).long()
labels         = input_ids.masked_fill(attention_mask == 0, -100)
```

### 4.2 Streaming text dataset — `ReadyTextDataset`

Streams the text `*-ready.txt`, tokenizing on the fly with `TokenizingCollator`.
The file is split into `world_size * num_workers` contiguous byte ranges (one per
(rank, worker)); a bounded host-RAM shuffle buffer reorders lines. Train/val
membership is decided by `zlib.crc32(line) % 1_000_000 < validation_rate*1e6`,
which the Rust preprocessors reproduce exactly. This path also supports
pattern-weighted loss (see §5); the packed path does not.

### 4.3 Loader configuration

- `drop_last=True` on train → **fixed batch shapes** so a single compiled graph
  is reused.
- Eval reads the sibling `*.val.bin` (packed) automatically; returns `None` if
  absent.
- `pin_memory`, `persistent_workers`, and `prefetch_factor` are enabled for the
  train loader.

---

## 5. Model (`modeling.py :: build_config`, `build_model`)

A modern decoder-only transformer built from a Hugging Face config, instantiated
with `AutoModelForCausalLM`. Two architectures are supported via `--arch`:

| `--arch` | Positional | Norm | MLP | QK-norm |
|---|---|---|---|---|
| `qwen3` (default) | RoPE | RMSNorm | SwiGLU (SiLU gate) | **yes** (per-head) |
| `llama` | RoPE | RMSNorm | SwiGLU | no |

CLI/config knob mapping:

| Trainer knob | Config field | Notes |
|---|---|---|
| `embed_size` | `hidden_size` | |
| `layer_num` | `num_hidden_layers` | |
| `head_num` | `num_attention_heads` | `head_dim = hidden/heads`, kept at 64; must be even (RoPE) |
| `kv_head_num` | `num_key_value_heads` | GQA; defaults to `head_num` (full MHA) |
| `intermediate_size` | `intermediate_size` | defaults to `round(8/3 · hidden / 128) · 128` |
| `rope_theta` | `rope_theta` | default 10000 |
| `input_size` | `max_position_embeddings` | 27 |
| `dropout` | `attention_dropout` | default 0 (underfit regime) |
| `tie_embeddings` | `tie_word_embeddings` | default False (untied; small vocab makes it cheap) |

`rms_norm_eps=1e-6`, `hidden_act="silu"`, `attn_implementation` from
`$ATTN_IMPLEMENTATION` (default `sdpa`), `use_cache=False` for training. When
resuming, `build_config` reloads the checkpoint's `config.json` via `AutoConfig`
and syncs the reported knobs to it.

**Attention masking note.** Rows are right-padded and pad positions are masked
out of the loss (`labels == -100`). Because attention is causal and pad tokens
sit *after* the real tokens, real-token predictions never attend to padding, so
the padding mask does not affect correctness.

---

## 6. Loss (`modeling.py :: lm_loss`)

Standard next-token cross-entropy over shifted logits, computed outside the model
(the HF model returns logits only):

```python
shift_logits = logits[:, :-1, :].float()        # fp32 for a stable softmax
shift_labels = labels[:, 1:]
```

Returns `(loss, ce, zloss)`:

- **CE:** `cross_entropy(..., ignore_index=-100, label_smoothing)` reduced over
  valid tokens. With the default `label_smoothing=0` this is the true per-token
  CE reported in logs and eval.
- **z-loss** (default coef `1e-4`): mean of `logsumexp(logits)²` over valid
  tokens — a log-partition penalty that keeps logits from drifting and stabilizes
  bf16 at higher LR. Added to the objective; reported separately.
- **logit soft-cap** (default off): `cap · tanh(logits / cap)` before the softmax.
- **sample weights** (streaming path only): optional per-row pattern weights
  multiply both the loss and the token count.

Returned `ce` and `zloss` are detached scalar tensors so evaluation and logging
can accumulate them on-device without extra syncs.

---

## 7. Optimizer (`optim.py`, `modeling.py :: make_optimizer`)

### 7.1 Muon

`Muon` implements MomentUm Orthogonalized by Newton-schulz. For each 2D weight it
maintains a momentum buffer, forms a (Nesterov) momentum gradient, orthogonalizes
it with a 5-step quintic Newton-Schulz iteration (`zeropower_via_newtonschulz5`,
run in bf16), and applies the update scaled by `max(1, rows/cols)**0.5` so the
step RMS roughly matches an Adam step regardless of matrix shape. Decoupled weight
decay is applied multiplicatively. Defaults: `lr=0.02`, `momentum=0.95`,
`nesterov=True`, `ns_steps=5`.

### 7.2 Parameter routing and CombinedOptimizer

`_classify_params` splits parameters:

- **Muon:** all ≥2D weights **except** `embed_tokens` and `lm_head`
  (orthogonalization is only meaningful for the transformer's weight matrices).
- **AdamW, decay:** the untied `lm_head`.
- **AdamW, no-decay:** token embeddings, all norm weights, biases (ndim < 2).

`make_optimizer` builds an AdamW (embeddings/head/norms) and a Muon (hidden
weights) and wraps them in `CombinedOptimizer`, a duck-typed optimizer that:

- exposes a **concatenated `param_groups`** so one scheduler scales every group;
- forwards `zero_grad` / `step`;
- serializes as `{"optimizers": [adamw_state, muon_state]}`.

AdamW is listed first so `param_groups[0]["lr"]` is the reported (embedding/head)
LR. `--optimizer adamw` bypasses all of this and uses a single AdamW with the
classic decay / no-decay split.

### 7.3 DDP correctness

This is the single-device Muon. Under DDP every rank holds identical
(all-reduced) gradients, so each rank computes the same orthogonalized update and
parameters stay bit-identical — the same guarantee any non-DDP-aware optimizer
relies on. It recomputes the Newton-Schulz iteration on every rank; a
bandwidth-optimal sharded variant is a future optimization, not a correctness
issue.

---

## 8. LR schedule (`modeling.py :: lr_factor`, `LRSchedule`)

`LRSchedule` is a minimal multiplicative scheduler (not `LambdaLR`, which requires
a real `Optimizer` subclass and so cannot wrap `CombinedOptimizer`). It records
each group's base LR and, on every `step()`, sets `lr = base · lr_factor(step)`.
Because all groups share one factor, the Muon:AdamW LR **ratio is constant** while
both follow the same curve. It (de)serializes just `last_epoch`.

`lr_factor` supports three shapes:

- **`wsd`** (default): linear warmup → constant `1.0` → cosine decay over the
  final `lr_decay_frac` (0.2) down to `lr_min_ratio` (0.1). Extending a run is
  cheap — raise `max_steps` and the stable phase just gets longer.
- **`cosine`**: warmup → cosine decay to `lr_min_ratio` over `lr_decay_steps`.
- **`constant`**: `1.0` throughout.

`lr_decay_steps` defaults to `max_steps`; `warmup_steps` defaults to
`clamp(2% of decay, 500, 2000)`.

---

## 9. Training loop (`trainer.py :: _train`)

```
setup_distributed ──► apply_auto_tuning ──► build tokenizer / config / model
     │
     ├─ optional torch.compile(inner)  then  wrap in DistributedDataParallel
     ├─ make_optimizer (CombinedOptimizer)  +  make_scheduler (LRSchedule)
     ├─ load_training_state (resume: weights already loaded in build_model)
     │
     └─ for epoch in range(epoch_num):
            make_loader(rank, world_size, epoch)          # per-epoch reshuffle
            manual iterator over the loader:
              ├─ all_ranks_alive(alive)  ── MIN all-reduce ─► stop in lockstep
              ├─ forward under autocast(bf16); loss = lm_loss(...) / grad_accum
              ├─ no_sync() on accumulation micro-steps (skip the DDP all-reduce)
              ├─ backward
              └─ on the sync micro-step:
                   clip_grad_norm_  ─► optimizer.step  ─► scheduler.step  ─► zero_grad
                   log every 50 steps; eval every eval_step; checkpoint every save_step
                   break when global_step >= max_steps
```

Key mechanics:

- **Lockstep epoch end.** Ranks fetch a batch, report liveness, and
  `all_ranks_alive` does a `MIN` all-reduce; as soon as any rank's loader is
  exhausted all ranks stop together — avoiding the classic DDP hang where a
  finished peer never issues its gradient all-reduce.
- **Gradient accumulation.** `grad_accum_steps` micro-batches accumulate before an
  optimizer step; `model.no_sync()` suppresses the all-reduce on all but the last
  micro-step so DDP communicates only on real steps.
- **Precision.** bf16 autocast by default. An fp16 request enables a GradScaler;
  but Muon skips the fp16 scaler path, so `optimizer==muon` + `fp16` is
  auto-promoted to bf16 (all target GPUs support it).
- **Global setup.** `cudnn.benchmark=True`, `set_float32_matmul_precision("high")`,
  TF32 matmul/cudnn enabled.

### Instrumentation

Every 50 steps the trainer logs true CE, z-loss, LR, grad-norm, and tokens/sec:

```text
epoch=1 step=5000 loss=2.19 ce=2.19 zloss=6.3e+01 lr=0.00056 gnorm=0.41 tok/s=1.2e+06
```

Metric tensors from the last micro-step are kept as detached device scalars and
converted to Python floats only at log time (no per-step sync). `tokens/sec`
counts real processed tokens across ranks over wall-clock between logs. The
startup header prints total / non-embedding parameter counts and a `6·N` FLOPs/
token estimate.

---

## 10. Distributed (`distributed.py`)

`setup_distributed()` reads `WORLD_SIZE` / `RANK` / `LOCAL_RANK` (set by
`torchrun`); with a single process it degrades to non-distributed mode and creates
no process group. Backend is NCCL on CUDA, gloo otherwise (`DIST_BACKEND`
overrides). `local_rank` is taken modulo the visible device count as a guard.

Collective helpers:

- `barrier` — device-aware `dist.barrier`.
- `reduce_loss_count(loss_sum, count)` — sums a `(loss_sum, count)` pair across
  ranks so eval is one global mean and the "no data" decision can't diverge.
- `all_ranks_alive(alive)` — `MIN` all-reduce for synchronized epoch termination.
- `reduce_mean`, `cleanup_distributed`.

Rank-0 does all logging, checkpoint writes (followed by a `barrier`), and the
optional guess-coverage sampling.

---

## 11. Autotune (`autotune.py`)

`detect_hardware` probes CPU count, system RAM, GPU name/memory, and bf16 support.
`apply_auto_tuning(args, device, world_size)` fills every `None` knob:

- **Architecture ladder** (`_choose_arch`, by GPU memory and `auto_profile`):
  `throughput` favors smaller/wider for tok/s; `quality` pushes capacity
  (underfit regime); `balanced` is between. All tiers keep `head_dim = 64`.
  On 24 GB: balanced → `512/16/8`, quality → `640/16/10`.
- **Effective batch is a global target** (4096, or 8192 for `throughput` on
  ≥48 GB). Each rank contributes `batch_size` per step, so
  `grad_accum_steps = ceil(target / (batch_size · world_size))`. DataLoader worker
  counts and the host-RAM shuffle buffer are divided by `world_size` to avoid
  oversubscribing CPU/RAM.
- **Optimizer/schedule defaults:** `muon`, `muon_lr=0.02`, AdamW `lr=6e-4`, `wsd`
  with `lr_decay_frac=0.2`, `z_loss_coef=1e-4`, `dropout=0`, untied embeddings,
  bf16, fused AdamW, `max_steps=50_000` (CUDA).
- `format_tuned_args` prints the full resolved configuration (shown by `DRY_RUN`).

On resume with a checkpoint `config.json`, the architecture knobs are taken from
the checkpoint rather than re-chosen.

---

## 12. Checkpointing & resume (`checkpointing.py`)

`save_training_state(dir)` writes:

- HF model weights via `unwrap_model(model).save_pretrained(dir)` (peels
  `torch.compile`'s `_orig_mod` and DDP's `.module`);
- `training_state.pt` — optimizer + scheduler + scaler state, `global_step`,
  `best_eval_loss`, `bad_eval_count`, Python/torch/CUDA RNG state, and `vars(args)`;
- `training_state.json` — a human-readable summary (step, best, effective batch,
  LR/schedule, precision, …), also consumed by `report.py`.

Checkpoint locations: `best-step` (new best eval), `last-step` (end of run and
optionally each eval), and rotated `checkpoints/step-N` (kept to
`save_total_limit`). `move_optimizer_state` moves loaded optimizer tensors to the
device, iterating the CombinedOptimizer's real sub-optimizer state dicts (its
merged `.state` view is a copy).

**Best/early-stop tracking.** On each eval, a new best saves `best-step` and
resets `bad_eval_count`; otherwise `bad_eval_count++`, and `early_stop` (>0)
stops the run after that many non-improving evals. `_metric_contract_changed`
resets best tracking when validation settings (`validation_rate`,
`eval_label_smoothing`, `eval_batches`, `input_size`) differ from the checkpoint,
and `--reset_best_on_resume` forces it — so a resumed run with a changed eval
contract doesn't compare incomparable numbers.

---

## 13. Evaluation

### 13.1 Cross-entropy eval (`trainer.py :: evaluate`)

Runs up to `eval_batches` from the val split under `no_grad` + autocast,
accumulates CE on-device in fp64 (one sync at the end), then
`reduce_loss_count` produces a single global mean across ranks.

### 13.2 Guess coverage (`evaluate_guessing.py`)

The task-native metric. `sample_passwords` generates from `<BOS>` with
`do_sample` (temperature/top-p), temporarily enabling `use_cache`, on the
unwrapped (eager) base model. `decode_password` keeps the characters strictly
after `<SEP>` up to `<EOS>`/`<PAD>`, rejecting malformed samples. `guess_coverage`
deduplicates guesses in generation order and reports coverage of a held-out set
(`load_test_passwords` decodes the `.val.bin`) — overall and, standalone, at
`1e6 / 1e7 / 1e8` guess thresholds.

Two ways to run it: the in-loop hook (`--eval_guessing`, rank-0 only, small
budget, logs `guess_cov`/`unique`/`valid` alongside eval) and the standalone
`scripts/evaluate_guessing.sh` for a large post-hoc budget.

---

## 14. Entry points, scripts and knobs

- **`scripts/train.sh`** counts visible GPUs and launches under
  `torch.distributed.run` when >1 (or multi-node), else in-process. It forwards
  `KNOB=value` environment variables to CLI flags, builds the vocab once before
  fan-out, splits host cores across ranks (`OMP_NUM_THREADS`), and sets NCCL
  error-handling env. Every training knob has an env alias (e.g. `ARCH`,
  `OPTIMIZER`, `MUON_LR`, `LR_SCHEDULER`, `MAX_STEPS`, `EVAL_GUESSING`,
  `COMPILE_MODEL`/`COMPILE_MODE`, `RESUME_FROM`).
- **`scripts/report.sh`** → `report.py`: geometry, param counts (meta-device
  instantiation, no memory), FLOPs estimate, and training-state summary, with an
  optional guess-coverage probe.
- **Preprocessing** (`scripts/preprocess.sh`, `scripts/pretokenize.sh`) is done
  **ahead of time** by native Rust tools (`src/`), producing the packed
  `.train.bin` / `.val.bin` / `.meta.json`. Tokenization is a byte-level table
  lookup — I/O bound, no GPU — and is byte-identical to the Python encoder.
- **Container** (`Dockerfile`) is training-only (no Rust, no run-time
  tokenization); mount the packed `.bin` files and an output volume, run with
  `--ipc=host` so DataLoader shared memory isn't capped.

---

## 15. `torch.compile` mode

The default compile mode is **`default`**. `reduce-overhead` (CUDA graphs) can be
faster but captures static output buffers; because the model output is consumed by
an external loss/backward and the same compiled module is reused for eval,
replaying the graph raises "accessing tensor output of CUDAGraphs that has been
overwritten by a subsequent run". Fixed batch shapes (`drop_last`) still let the
`default` mode fuse and reuse a single graph, which is the dominant win here.
`reduce-overhead` remains available via `COMPILE_MODE` for stacks where it works.

---

## 16. Design decisions & known limitations

- **Muon under DDP is correct but redundant** — every rank recomputes the
  Newton-Schulz step on identical gradients (§7.3). A sharded variant would save
  compute on multi-GPU nodes.
- **Length bucketing was deferred.** Variable-width batches would reduce padding
  compute but defeat the fixed-shape CUDA-graph/`compile` capture that dominates
  speed at 27-token sequences. Dedup is already exact (Rust external-sort). See
  `ROADMAP.md`.
- **Pattern-weighted loss is text-path only.** The packed `.bin` path ignores it
  (a warning is printed); porting a per-row weight column into the packed format
  is future work.
- **Cross-entropy has an entropy floor.** Passwords are high-entropy, so part of
  the CE is irreducible. The guess-coverage metric exists precisely because CE can
  plateau while (or without) real cracking performance changing — see the
  diagnosis and experiment plan in `ROADMAP.md`.
