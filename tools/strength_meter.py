"""Password strength meter driven by a trained PagPass model.

A generative password model *is* a strength estimator: the probability it assigns
to a password is how guessable that password is. This tool scores a password two
ways:

  * bits = -log2 P(password)  — model surprisal; higher = stronger.
  * guess number             — the Monte-Carlo estimate (Dell'Amico & Filippone,
    2015) of how many guesses an optimal attacker using this model would need,
    i.e. "cracked at roughly the 10^N-th guess". Higher = stronger.

The guess number needs a one-time calibration sample from the model (cached to
disk). Calibration auto-tunes its batch size to the GPU and can fan out across
every visible GPU (it is embarrassingly parallel).

GPU-only: a transformer forward on CPU is far too slow to be useful here, so this
tool requires CUDA.

Usage:
  python tools/strength_meter.py --model_dir ./model/best-step hunter2 'Tr0ub4dour&3'
  python tools/strength_meter.py --model_dir ./model/best-step        # interactive
  echo "correcthorsebatterystaple" | python tools/strength_meter.py --model_dir ./model/best-step -
"""

import argparse
import math
import os
import shutil
import sys
import tempfile
from contextlib import nullcontext

import numpy as np
import torch

# Make `pagpass_training` importable when run as a bare script from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pagpass_training.tokenizer import StreamingCharTokenizer  # noqa: E402


# --------------------------------------------------------------------------- #
# Tokenization (mirrors src/lib.rs::token_row_from_password)
# --------------------------------------------------------------------------- #

def char_kind(byte: int) -> str:
    ch = chr(byte)
    if ch.isascii() and ch.isalpha():
        return "L"
    if ch.isascii() and ch.isdigit():
        return "N"
    return "S"


def password_to_ids(password: str, tokenizer: StreamingCharTokenizer, input_size: int):
    """BOS, char-class run-length pattern tokens, SEP, per-byte tokens, EOS."""

    raw = password.encode("utf-8", "surrogatepass")
    ids = [tokenizer.bos_token_id]

    idx, n = 0, len(raw)
    while idx < n:
        kind = char_kind(raw[idx])
        start = idx
        idx += 1
        while idx < n and char_kind(raw[idx]) == kind:
            idx += 1
        ids.append(tokenizer.encoder.get("{}{}".format(kind, idx - start), tokenizer.unk_token_id))

    ids.append(tokenizer.sep_token_id)
    for byte in raw:
        ids.append(tokenizer.encoder_bytes.get(bytes([byte]), tokenizer.unk_token_id))
    ids.append(tokenizer.eos_token_id)

    truncated = len(ids) > input_size
    if truncated:
        ids = ids[:input_size]
        ids[-1] = tokenizer.eos_token_id
    return ids, truncated


# --------------------------------------------------------------------------- #
# Scoring helpers
# --------------------------------------------------------------------------- #

def _amp_dtype(precision):
    if precision == "fp32":
        return None
    return torch.bfloat16 if precision == "bf16" else torch.float16


def _is_oom(err: BaseException) -> bool:
    return isinstance(err, torch.cuda.OutOfMemoryError) or (
        isinstance(err, RuntimeError) and "out of memory" in str(err).lower()
    )


@torch.no_grad()
def batch_logprob(model, ids: torch.Tensor, pad_id: int, amp_dtype) -> torch.Tensor:
    """Natural-log P(sequence) for each right-padded row (pad targets masked)."""

    attn = (ids != pad_id).long()
    autocast = torch.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else nullcontext()
    with autocast:
        logits = model(input_ids=ids, attention_mask=attn).logits.float()
    logp = torch.log_softmax(logits[:, :-1, :], dim=-1)
    targets = ids[:, 1:]
    tok_lp = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    mask = (targets != pad_id).float()
    return (tok_lp * mask).sum(dim=1)


def _pad_rows(rows, width: int, pad_id: int, device) -> torch.Tensor:
    out = torch.full((len(rows), width), pad_id, dtype=torch.long)
    for i, r in enumerate(rows):
        r = r[:width]
        out[i, : len(r)] = torch.tensor(r, dtype=torch.long)
    return out.to(device)


def _auto_batch(model, input_size: int, sampling: bool, device) -> int:
    """Heuristic starting batch from free VRAM; OOM backoff handles overshoot."""

    free, _ = torch.cuda.mem_get_info(device)
    cfg = model.config
    n_layers = cfg.num_hidden_layers
    n_kv = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    vocab = cfg.vocab_size
    if sampling:
        # Generation is dominated by the KV cache (bf16): 2*L*n_kv*hd*seq, plus
        # per-step activations -> keep a wider margin (0.3) to usually fit first try.
        per_sample = 2 * n_layers * n_kv * head_dim * input_size * 2
        frac = 0.3
    else:
        # Scoring is dominated by fp32 logits + the log_softmax copy.
        per_sample = input_size * vocab * 4 * 3
        frac = 0.5
    batch = int(frac * free / max(1, per_sample))
    return max(256, min(batch, 131_072))


# --------------------------------------------------------------------------- #
# Calibration (single shard) — sampling or scoring, auto-batch + OOM backoff
# --------------------------------------------------------------------------- #

@torch.no_grad()
def build_calibration(model, tokenizer, device, n, batch, input_size, amp_dtype,
                      seed=0, tag=""):
    """Sample N passwords from the model and return their natural-log probs."""

    if batch <= 0:
        batch = _auto_batch(model, input_size, sampling=True, device=device)
    torch.manual_seed(seed)
    prev_cache = model.config.use_cache
    model.config.use_cache = True
    autocast = torch.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else nullcontext()
    logps, produced = [], 0
    try:
        while produced < n:
            take = min(batch, n - produced)
            try:
                start = torch.full((take, 1), tokenizer.bos_token_id, dtype=torch.long, device=device)
                with autocast:
                    gen = model.generate(
                        input_ids=start, do_sample=True, temperature=1.0, top_p=1.0,
                        max_new_tokens=input_size - 1,
                        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                    )
                if gen.shape[1] < input_size:
                    pad = torch.full((gen.shape[0], input_size - gen.shape[1]),
                                     tokenizer.pad_token_id, dtype=torch.long, device=device)
                    gen = torch.cat([gen, pad], dim=1)
                lp = batch_logprob(model, gen[:, :input_size], tokenizer.pad_token_id, amp_dtype)
                logps.append(lp.float().cpu().numpy())
                produced += take
                print("  {}sampling: {}/{} (batch {})".format(tag, produced, n, batch),
                      end="\r", file=sys.stderr)
            except Exception as err:  # noqa: BLE001
                if _is_oom(err) and batch > 256:
                    torch.cuda.empty_cache()
                    batch = max(256, batch // 2)
                    print("  {}OOM -> batch {}                 ".format(tag, batch), file=sys.stderr)
                    continue
                raise
    finally:
        model.config.use_cache = prev_cache
    print(" " * 60, end="\r", file=sys.stderr)
    return np.concatenate(logps)


@torch.no_grad()
def calibration_from_bin(model, bin_path, n, batch, input_size, pad_id, device, amp_dtype,
                         seed=0, tag=""):
    """Fast calibration: score real passwords from a packed .val.bin."""

    if batch <= 0:
        batch = _auto_batch(model, input_size, sampling=False, device=device)
    data = np.memmap(bin_path, dtype=np.uint8, mode="r")
    rows = data.shape[0] // input_size
    data = data[: rows * input_size].reshape(rows, input_size)
    n = min(n, rows)
    rng = np.random.default_rng(seed)
    idx = rng.choice(rows, size=n, replace=False) if n < rows else np.arange(rows)

    logps, i = [], 0
    while i < n:
        take = min(batch, n - i)
        try:
            sel = idx[i : i + take]
            ids = torch.from_numpy(np.asarray(data[sel])).to(torch.long).to(device)
            logps.append(batch_logprob(model, ids, pad_id, amp_dtype).float().cpu().numpy())
            i += take
            print("  {}scoring: {}/{} (batch {})".format(tag, i, n, batch), end="\r", file=sys.stderr)
        except Exception as err:  # noqa: BLE001
            if _is_oom(err) and batch > 256:
                torch.cuda.empty_cache()
                batch = max(256, batch // 2)
                print("  {}OOM -> batch {}                 ".format(tag, batch), file=sys.stderr)
                continue
            raise
    print(" " * 60, end="\r", file=sys.stderr)
    return np.concatenate(logps)


def compute_shard(model, tokenizer, device, amp_dtype, args, n, seed, tag=""):
    if n <= 0:
        return np.empty(0, dtype=np.float32)
    if args.calib_bin:
        return calibration_from_bin(model, args.calib_bin, n, args.calib_batch, args.input_size,
                                    tokenizer.pad_token_id, device, amp_dtype, seed=seed, tag=tag)
    return build_calibration(model, tokenizer, device, n, args.calib_batch, args.input_size,
                             amp_dtype, seed=seed, tag=tag)


# --------------------------------------------------------------------------- #
# Multi-GPU calibration: one process per GPU, each computes a shard
# --------------------------------------------------------------------------- #

def _calib_worker(rank, world, arg_vars, out_dir):
    args = argparse.Namespace(**arg_vars)
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    tokenizer = StreamingCharTokenizer(args.vocabfile_path)
    model = load_model(args.model_dir, device)
    amp_dtype = _amp_dtype(args.precision)

    base, rem = divmod(args.calib_samples, world)
    my_n = base + (1 if rank < rem else 0)
    tag = "[gpu{}] ".format(rank)
    lp = compute_shard(model, tokenizer, device, amp_dtype, args, my_n, seed=1234 + rank, tag=tag)
    np.save(os.path.join(out_dir, "shard_{}.npy".format(rank)), lp)


def run_multigpu_calibration(args, world) -> np.ndarray:
    import torch.multiprocessing as mp

    out_dir = tempfile.mkdtemp(prefix="pgcalib_")
    try:
        print("Calibrating across {} GPUs ({} samples total) ...".format(world, args.calib_samples),
              file=sys.stderr)
        mp.spawn(_calib_worker, args=(world, vars(args), out_dir), nprocs=world, join=True)
        shards = [np.load(os.path.join(out_dir, "shard_{}.npy".format(r))) for r in range(world)]
        return np.concatenate(shards)
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Guess-number estimate
# --------------------------------------------------------------------------- #

def guess_log10(target_lp: float, calib_lp: np.ndarray) -> tuple:
    n = calib_lp.size
    sel = calib_lp[calib_lp >= target_lp]
    if sel.size == 0:
        return 0.0, "<"
    m = float((-sel).max())
    log_g = m + math.log(np.exp(-sel - m).sum()) - math.log(n)
    return log_g / math.log(10.0), (">=" if sel.size == n else "")


STRENGTH_BANDS = [(3, "very weak"), (6, "weak"), (9, "moderate"), (12, "strong"),
                  (float("inf"), "very strong")]


def strength_label(log10_guesses: float) -> str:
    for threshold, label in STRENGTH_BANDS:
        if log10_guesses < threshold:
            return label
    return "very strong"


# --------------------------------------------------------------------------- #
# Model + scoring
# --------------------------------------------------------------------------- #

def load_model(model_dir: str, device: torch.device):
    from transformers import AutoModelForCausalLM
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()
    model = AutoModelForCausalLM.from_pretrained(model_dir)
    return model.to(device).eval()


def score_passwords(passwords, model, tokenizer, device, input_size, amp_dtype, calib_lp):
    rows, metas = [], []
    for pw in passwords:
        ids, truncated = password_to_ids(pw, tokenizer, input_size)
        rows.append(ids)
        metas.append(truncated)
    ids_tensor = _pad_rows(rows, input_size, tokenizer.pad_token_id, device)
    lps = batch_logprob(model, ids_tensor, tokenizer.pad_token_id, amp_dtype).float().cpu().numpy()

    results = []
    for pw, lp, truncated in zip(passwords, lps, metas):
        entry = {"password": pw, "logprob": float(lp),
                 "bits": -lp / math.log(2.0), "truncated": truncated}
        if calib_lp is not None:
            g10, bound = guess_log10(float(lp), calib_lp)
            entry.update(log10_guesses=g10, bound=bound, label=strength_label(g10))
        results.append(entry)
    return results


def print_results(results, calib_lp):
    for r in results:
        line = "{:<28} bits={:6.2f}".format(_short(r["password"]), r["bits"])
        if calib_lp is not None:
            g, bound = r["log10_guesses"], r["bound"]
            if bound == "<":
                guesses = "< 10^1 (guessed immediately)"
            elif bound == ">=":
                guesses = ">= 10^{:.1f} (beyond calibration)".format(g)
            else:
                guesses = "~ 10^{:.1f} guesses".format(g)
            line += "   {:<32}  {}".format(guesses, r["label"])
        if r["truncated"]:
            line += "   [truncated to model width]"
        print(line)


def _short(pw: str) -> str:
    return pw if len(pw) <= 26 else pw[:23] + "..."


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description="Neural password strength meter.")
    parser.add_argument("passwords", nargs="*", help="Passwords to score ('-' reads stdin).")
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--vocabfile_path", default="./tokenizer/vocab.json")
    parser.add_argument("--input_size", type=int, default=27)
    parser.add_argument("--gpus", type=int, default=0,
                        help="GPUs for calibration (0 = all visible; 1 = single).")
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="bf16")
    parser.add_argument("--calib_samples", type=int, default=500_000,
                        help="Samples for the guess-number estimate (0 = bits only).")
    parser.add_argument("--calib_batch", type=int, default=0,
                        help="Per-step batch (0 = auto-tune to VRAM, with OOM backoff).")
    parser.add_argument("--calib_cache", default=None, help="Cache/reuse the sample (.npy).")
    parser.add_argument("--calib_bin", default=None,
                        help="Packed *.val.bin to score for calibration instead of generating.")
    parser.add_argument("--rebuild_calib", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        sys.exit("error: this tool requires a CUDA GPU (CPU inference is too slow).")

    primary = torch.device("cuda:0")
    n_visible = torch.cuda.device_count()
    world = args.gpus if args.gpus > 0 else n_visible
    world = min(world, n_visible)  # never ask for more GPUs than exist
    use_multigpu = world > 1  # multi-GPU only helps when building a fresh calibration

    tokenizer = StreamingCharTokenizer(args.vocabfile_path)

    # ----- calibration -----
    calib_lp = None
    need_calib = args.calib_samples > 0
    have_cache = args.calib_cache and os.path.isfile(args.calib_cache) and not args.rebuild_calib

    model = None
    if need_calib and have_cache:
        calib_lp = np.load(args.calib_cache)
        print("Loaded calibration: {} samples from {}".format(calib_lp.size, args.calib_cache),
              file=sys.stderr)
    elif need_calib and use_multigpu:
        calib_lp = run_multigpu_calibration(args, world)
        if args.calib_cache:
            np.save(args.calib_cache, calib_lp)
            print("Saved calibration to {}".format(args.calib_cache), file=sys.stderr)
    elif need_calib:
        model = load_model(args.model_dir, primary)
        amp = _amp_dtype(args.precision)
        how = "scoring {}".format(args.calib_bin) if args.calib_bin else "sampling"
        print("Building calibration ({} samples, {}) on {} ...".format(
            args.calib_samples, how, primary), file=sys.stderr)
        calib_lp = compute_shard(model, tokenizer, primary, amp, args, args.calib_samples, seed=0)
        if args.calib_cache:
            np.save(args.calib_cache, calib_lp)
            print("Saved calibration to {}".format(args.calib_cache), file=sys.stderr)

    if calib_lp is not None:
        gmin, _ = guess_log10(float(calib_lp.max()), calib_lp)
        gmax, _ = guess_log10(float(calib_lp.min()), calib_lp)
        print("Guess-number range estimable: ~10^{:.1f} .. ~10^{:.1f} ({} samples)".format(
            gmin, gmax, calib_lp.size), file=sys.stderr)

    # ----- model for scoring queries (single device) -----
    if model is None:
        model = load_model(args.model_dir, primary)
    amp = _amp_dtype(args.precision)

    # ----- gather passwords -----
    passwords = []
    for p in args.passwords:
        if p == "-":
            passwords.extend(line.rstrip("\n") for line in sys.stdin if line.strip())
        else:
            passwords.append(p)

    if passwords:
        print_results(score_passwords(passwords, model, tokenizer, primary,
                                      args.input_size, amp, calib_lp), calib_lp)
        return

    print("Enter a password to score (empty line or Ctrl-D to quit):", file=sys.stderr)
    try:
        while True:
            pw = input("> ")
            if pw == "":
                break
            print_results(score_passwords([pw], model, tokenizer, primary,
                                          args.input_size, amp, calib_lp), calib_lp)
    except (EOFError, KeyboardInterrupt):
        print(file=sys.stderr)


if __name__ == "__main__":
    main()
