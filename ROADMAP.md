# PagPass Trainer — Optimization Roadmap

Goal: break the **eval_loss ≈ 2.13** plateau with modern (2024–2025) training
techniques, then measure the gains with a **task-native metric** (guess
coverage), not just cross-entropy.

---

## Implementation status — branch `feat/modern-arch-muon-fresh`

A fresh-start rewrite (no GPT-2 / old-checkpoint compatibility). Validated on an
RTX 4090 with a tiny sliced dataset (single-GPU, resume, `torch.compile`, 2-rank
DDP, guess-coverage, report).

| WS | Item | Status |
|---|---|---|
| WS-0 | Instrumentation: true CE, z-loss, grad-norm, tokens/sec, params/FLOPs header; `report.py` | ✅ done |
| WS-1 | Autotune S/M/L ladder for the modern model (head_dim 64) | ✅ done |
| WS-2 | Modern arch: **Qwen3** default (RoPE+RMSNorm+SwiGLU+QK-norm), `--arch llama` alt; dropout 0, untied embeddings | ✅ done |
| WS-2b | Loss: z-loss (default 1e-4), optional logit soft-cap, no smoothing by default | ✅ done |
| WS-3 | **Muon** optimizer for hidden weights + AdamW for embeddings/head/norms (`CombinedOptimizer`) | ✅ done |
| WS-4 | **WSD** (warmup-stable-decay) schedule + higher peak LR; cosine/constant still available | ✅ done |
| WS-5 | **Guess-coverage** eval: in-loop hook + standalone `evaluate_guessing.py` | ✅ done |
| WS-6 | Length bucketing | ⏸ **deferred** — variable-width batches defeat the fixed-shape CUDA-graph capture that is the dominant speed win at 27-token sequences. Dedup is already exact (Rust external-sort). Revisit only if profiling shows padding compute dominates. |
| WS-7 | Throughput | ◑ partial — `torch.compile` validated on the new arch; KV-cache used in guess sampling. FP8 intentionally skipped (pointless at seqlen 27). |

**New defaults:** `--arch qwen3`, `--optimizer muon` (`--muon_lr 0.02`),
`--lr_scheduler wsd`, `--learning_rate 6e-4` (AdamW group), `--z_loss_coef 1e-4`,
`--dropout 0`, untied embeddings. Everything is flag-gated; `--optimizer adamw`
and `--lr_scheduler cosine` reproduce a classic run.

Original plan (rationale + sequencing) follows unchanged.

---

## 1. Diagnosis (why we're stuck)

Evidence from the current runs (`log/log/streaming-*.log`, `dataset/*.meta.json`):

| Signal | Value | Meaning |
|---|---|---|
| Run 1 cosine 2e‑4→2e‑5, 0→50k | eval 2.258 @2k → **2.130 @50k** | ~all gain by ~10k; the 40k-step tail bought <0.1 nats |
| Run 2 warm restart, LR lifted to **1.1e‑4** | eval 2.130 → **2.134 → 2.134** | Higher LR did **nothing** — not schedule-bound |
| Train vs eval | train 2.20 (incl. 0.01 smoothing) ≈ eval 2.13 | **Underfitting**, not overfitting |
| Data consumed | 50k × 4096 = **204M / 1,505M rows = 13.6%** of one epoch | **Data is not the limiter** |
| Model size | 384 / 12 / 8, ~**21M params**, GPT‑2 (2019) arch | Capacity- / architecture-bound |
| Perplexity | e^2.13 ≈ **8.4** per char (vs uniform ln 135 = 4.9 nats) | Real structure learned; unknown how much headroom remains |

**Conclusion:** the plateau is **capacity + architecture bound**. Prioritize
(a) more/better-used parameters and (b) an optimizer that converges further per
FLOP. Schedule/LR tuning is a second-order effect here (already disproven by the
warm restart). Regularization would make it *worse* (we're underfitting).

**Current model config** (`pagpass_training/modeling.py`, `autotune.py::_choose_arch`):
`n_embd=384, n_layer=12, n_head=8, n_positions=27, vocab=135`, tied embeddings,
**learned absolute** positional embeddings, GELU MLP, LayerNorm, dropout 0.1,
AdamW (β=0.9/0.95), cosine LR, bf16, torch.compile.

**Baseline to beat:** `eval_loss = 2.1308` @ 50k steps (`model/best-step`), and —
once WS‑5 lands — its guess-coverage number. Every workstream A/Bs against this.

---

## 2. Workstreams (priority order)

Ordered by **confidence × impact / effort**. WS‑0 and WS‑5 are prerequisites for
trusting every later result.

### WS‑0 — Instrumentation & honest baseline *(do first, ~0.5 day)*
Without these, we can't tell a real win from noise.
- Log **train CE without smoothing**, **grad-norm**, **tokens/sec**, and
  **LR** every eval. Currently smoothing inflates train loss and hides the
  train/eval gap.
- Record **params** and **FLOPs/token** in the run header (already prints
  `num_parameters`; add a 6·N·tokens estimate).
- Add a `SEED` sweep helper (3 seeds) so we quote mean ± range, not single runs.
- **Files:** `pagpass_training/trainer.py` (logging block ~L245, eval print).
- **Exit criterion:** a one-line `scripts/report.sh` that prints baseline
  eval_loss, true train CE, and tokens/sec for `model/best-step`.

### WS‑1 — Scale capacity *(highest confidence, ~1 day)*
We're underfitting with 21M params on 1.5B rows. This is the single most
reliable way to move 2.13, and it's cheap here (27-token sequences → tiny
attention cost, compute is ~all in the MLP/embeddings).
- Sweep three sizes, holding the token budget fixed (~1B tokens ≈ 100k steps
  @ effective batch, well under one epoch):
  | Tag | n_embd / n_layer / n_head | ~params | Notes |
  |---|---|---|---|
  | S (baseline) | 384 / 12 / 8 | ~21M | reference |
  | M | 512 / 16 / 8 | ~50M | fits 4090 at batch ~768 |
  | L | 768 / 12 / 12 | ~85M | may need `--gradient_checkpointing` on 24GB |
- Bigger model → smaller micro-batch; keep **effective batch fixed** (autotune
  already scales `grad_accum` to the 4096/8192 target) so LR transfers.
- **Files:** already supported via `--embed_size/--layer_num/--head_num`; extend
  `autotune.py::_choose_arch` "quality" tier and add an `xl` profile.
- **Flags:** `EMBED_SIZE=512 LAYER_NUM=16 HEAD_NUM=8 AUTO_PROFILE=quality sh scripts/train.sh`
- **Expected:** M/L should break 2.13 if the plateau is capacity (high prior).
  If **L also plateaus at ~2.13 → we've hit the entropy floor** (see §5).
- **Risk:** OOM at L on a single 4090 → grad checkpointing or run on the
  multi-GPU vast box (DDP already in place).

### WS‑2 — Modernize the architecture *(high impact, ~2–3 days)*
Swap the 2019 GPT‑2 block for the Llama/nanoGPT-speedrun stack. Each of these is
independently worth loss-per-param at fixed size; together they're the biggest
architectural lever. Cleanest route: **add an `--arch` switch** and instantiate a
modern HF config instead of hand-rolling.
- **`--arch llama`** → `LlamaForCausalLM` with a tiny config: gives **RoPE**
  (huge at 27-token context, replaces learned abs-pos), **RMSNorm**, and
  **SwiGLU** MLP out of the box, SDPA/flash compatible.
- **`--arch qwen3`** → `Qwen3ForCausalLM` tiny config: same as above **plus
  QK-norm** (lets us push LR higher without attention blow-ups).
- **Drop dropout to 0** (we're underfitting; dropout only helps when overfitting).
- **Untie** input/output embeddings at this vocab size (135) — cheap, small win.
- Optional: **z-loss** (`+ 1e‑4 · mean(logsumexp(logits)²)`) and **logit
  soft-capping** for softmax stability at higher LR.
- **Files:** `modeling.py::build_config` (branch on `args.arch`),
  `trainer.py` model instantiation (~L162–181), `causal_lm_loss` (add z-loss
  behind `--z_loss`), `make_optimizer` no-decay match (add `"norm"` so RMSNorm
  params land in the no-decay group), `cli.py` (`--arch`, `--z_loss`,
  `--tie_embeddings`), `autotune.py` (dropout defaults → 0).
- **Validation:** train `llama`/`qwen3` at size **S** to isolate arch from
  capacity; expect a measurable drop vs GPT‑2‑S at equal params/tokens.
- **Risk:** `torch.compile` + a new arch may need a recompile pass; checkpoint
  format changes (keep GPT‑2 as the default `--arch gpt2` for resume compat).

### WS‑3 — Muon optimizer *(high impact, ~2 days)*
The core of the modded-nanoGPT speedruns: orthogonalize the momentum update on
2D weight matrices (Newton–Schulz), ~1.5–2× progress-per-step vs AdamW at this
scale. Note the warm-restart result says AdamW's *basin* is found — Muon's value
here is reaching a **deeper** basin per FLOP, which is exactly the underfit case.
- Add `pagpass_training/muon.py` (standard Muon: NS5 orthogonalization in fp32,
  DDP-aware gather). Route **2D hidden weights → Muon**; embeddings, `lm_head`,
  norms, biases → **AdamW** (Muon is undefined on 1D/embedding params).
- Two param groups stepped together each optimizer step; both need a scheduler
  entry. Muon's optimal LR differs from AdamW's — sweep Muon LR ∈ {0.02, 0.05}.
- **Files:** new `muon.py`; `modeling.py::make_optimizer` (build both, return a
  small wrapper or `(muon, adamw)` tuple); `trainer.py` step/zero_grad/scheduler
  plumbing (~L200, L273, and the optimizer-step site in the loop);
  `checkpointing.py` (save/load both optimizer states); `cli.py`
  (`--optimizer {adamw,muon}`, `--muon_lr`).
- **Validation:** Muon vs AdamW at size **M**, equal tokens; compare eval_loss
  and tokens/sec (NS iteration adds a little overhead — confirm net win).
- **Risk:** DDP + `torch.compile` interplay with the custom NS step; validate on
  the 2-rank path (already exercised) before a long run.

### WS‑4 — Schedule & LR ceiling *(medium, ~0.5 day)*
The cosine tail wasted ~40k steps for <0.1 nats. Two cheap changes:
- **WSD schedule** (Warmup–Stable–Decay): warmup → long constant high-LR →
  short (final ~20%) decay. Keeps LR productive far longer than cosine and makes
  "train longer" cheap (extend the stable phase, no re-warm needed).
- **Peak-LR sweep from scratch** with the new arch/optimizer: 2e‑4 is low for a
  4096 batch; test 6e‑4 / 1e‑3 (QK-norm/z-loss make high LR safe).
- **Files:** `modeling.py::lr_factor` (add `wsd` branch), `cli.py` choices,
  `autotune.py` (`lr_scheduler` default, decay-fraction knob).
- **Note:** only meaningful *after* WS‑1/2/3 change the arch — a schedule can't
  fix a capacity wall (proven by the warm restart).

### WS‑5 — Task-native evaluation: guess coverage *(do early, ~1–1.5 days)*
**Cross-entropy is a proxy; cracking coverage is the product.** CE can move while
coverage doesn't (and vice-versa). This is how PassGPT/PagPassGPT-class models are
actually judged and is required to trust every other workstream.
- New `scripts/evaluate_guessing.py`: sample **N** passwords from the model
  (HF `generate`, batched, dedup on the fly), then measure **unique hit-rate**
  against a held-out test set (reuse the `.val.bin` split or a separate leak).
- Report **coverage @ {1e6, 1e7, 1e8} guesses** and dedup rate. Optionally
  compare to a raw n-gram/PCFG baseline for context.
- Wire a lightweight version into eval (every K evals) so runs are ranked by the
  real metric, gated behind `--eval_guessing`.
- **Files:** new script; small hook in `trainer.py::evaluate`; sampling helper in
  `modeling.py`. Uses the packed vocab already in `tokenizer/vocab.json`.
- **Payoff:** tells us whether "2.13 → 2.05" (if we get it) is worth shipping,
  and whether we're near the **entropy floor** (§5) or just under-optimized.

### WS‑6 — Data & tokenization refinements *(medium, opt-in)*
Data isn't the current bottleneck (13.6% seen), but for the *next* plateau:
- **Curriculum / length bucketing:** group by password length to cut pad waste
  (n_positions=27 pads short rows heavily) — more real tokens per batch.
- **Dedup quality:** confirm the Rust external-sort dedup is exact across the
  full 41GB; near-dup templates inflate easy loss.
- **Pattern-weighted loss** exists on the text path but is dropped on `.bin`
  (`trainer.py` L157). If WS‑5 shows tail patterns matter, port a precomputed
  per-row weight column into the packed format.
- **Files:** `data.py` (bucketed sampler / packed layout), `src/` (weight column
  in the `.bin` writer + `meta.json`).

### WS‑7 — Throughput & serving *(opt-in, already strong)*
Training speed is not the blocker, but for larger models / faster iteration:
- Confirm **torch.compile mode** (`max-autotune` vs default) net win at the new
  sizes; capture one CUDA graph (fixed shapes already via `drop_last`).
- FP8 (Transformer Engine) is likely not worth it at 27-token seqs — skip.
- For WS‑5 sampling throughput: KV-cache + batched generate; this dominates
  guess-coverage eval time.

---

## 3. Sequencing (suggested)

```
WS‑0  instrumentation ──┐
WS‑5  guess-coverage ───┴─► trustworthy baseline (eval_loss + coverage)
        │
        ▼
WS‑1  scale S→M→L  ─────►  is it capacity or the floor?   (highest confidence)
        │
        ├─ if 2.13 breaks ─► WS‑2 (arch) + WS‑3 (Muon) at the best size
        │                     then WS‑4 (schedule/LR) to squeeze
        │
        └─ if L still ~2.13 ► §5 floor probe; pivot effort to WS‑5 coverage
                              (a smaller model with better sampling may crack
                               more even at equal CE)
```

Fastest single experiment that tells us the most: **WS‑1 size L** (with WS‑0/WS‑5
in place). It answers "capacity vs floor" in one run.

---

## 4. Ablation protocol (so results are real)

- One variable per run; **equal token budget** and **equal effective batch**.
- 3 seeds for anything within ~0.02 nats; quote mean ± range.
- Always report **both** metrics: eval CE (no smoothing) **and** coverage@1e7.
- Keep `--arch gpt2` + AdamW as the frozen control; every change A/Bs against
  `model/best-step` (2.1308).
- Log tokens/sec — a 1% loss win that halves throughput may not be worth it.

---

## 5. The entropy-floor question (know when to stop)

Passwords are high-entropy; some of 2.13 is irreducible randomness we *cannot*
model. Two ways to locate the floor:
1. **Capacity ladder (WS‑1):** if S→M→L keeps dropping, we're capacity-bound and
   should keep scaling. If **L flattens at ~2.13**, that *is* the floor for this
   data/tokenization — stop chasing CE.
2. **Reference baseline:** compute a simple **char n-gram / order-k Markov** CE on
   the same split. If the 21M model is already near the n-gram floor, only
   architecture/sampling (not size) will help.

If we're at the floor, **CE is the wrong target** — pivot entirely to WS‑5:
better sampling, temperature/nucleus tuning, and dedup can raise *cracking
coverage* with no change in CE.

---

## 6. Quick-win shortlist (if time-boxed to ~2 days)

1. WS‑0 logging + WS‑5 coverage script (trust the metric).
2. WS‑1 size **M** (512/16/8) run to 100k — most likely to beat 2.13.
3. WS‑2 `--arch llama` (RoPE+RMSNorm+SwiGLU) at size M — stack the arch win.

Everything is gated behind flags with GPT‑2 + AdamW as the default, so `main`
stays reproducible and resumable while we experiment on branches.
