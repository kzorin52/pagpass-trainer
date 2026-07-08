"""Password strength meter driven by a trained PagPass model.

A generative password model *is* a strength estimator: the probability it assigns
to a password is how guessable that password is. This tool scores a password two
ways:

  * bits = -log2 P(password)  — model surprisal; higher = stronger.
  * guess number             — the Monte-Carlo estimate (Dell'Amico & Filippone,
    2015) of how many guesses an optimal attacker using this model would need,
    i.e. "cracked at roughly the 10^N-th guess". Higher = stronger.

The guess number needs a one-time calibration sample from the model (cached to
disk), so the first run is slower; later runs — including comparing a 62k-step
checkpoint against a 100k-step one — reuse or rebuild their own cache.

Usage:
  python tools/strength_meter.py --model_dir ./model/best-step hunter2 'Tr0ub4dour&3'
  python tools/strength_meter.py --model_dir ./model/best-step        # interactive
  echo "correcthorsebatterystaple" | python tools/strength_meter.py --model_dir ./model/best-step -

Compare two checkpoints (use separate caches):
  python tools/strength_meter.py --model_dir ./model/best-step  --calib_cache calib_62k.npy  <pw...>
  python tools/strength_meter.py --model_dir ./model/best-100k  --calib_cache calib_100k.npy <pw...>
"""

import argparse
import math
import os
import sys

import numpy as np
import torch

# Make `pagpass_training` importable when run as a bare script from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pagpass_training.tokenizer import StreamingCharTokenizer  # noqa: E402


def char_kind(byte: int) -> str:
    # Mirrors src/lib.rs::char_kind exactly.
    ch = chr(byte)
    if ch.isascii() and ch.isalpha():
        return "L"
    if ch.isascii() and ch.isdigit():
        return "N"
    return "S"


def password_to_ids(password: str, tokenizer: StreamingCharTokenizer, input_size: int):
    """Replicate src/lib.rs::token_row_from_password (no padding here).

    BOS, one run-length pattern token per char-class run (UNK if the run length
    is not in the vocab, e.g. > 12), SEP, one token per literal byte, EOS.
    """

    raw = password.encode("utf-8", "surrogatepass")
    ids = [tokenizer.bos_token_id]

    idx = 0
    n = len(raw)
    while idx < n:
        kind = char_kind(raw[idx])
        start = idx
        idx += 1
        while idx < n and char_kind(raw[idx]) == kind:
            idx += 1
        token = "{}{}".format(kind, idx - start)
        ids.append(tokenizer.encoder.get(token, tokenizer.unk_token_id))

    ids.append(tokenizer.sep_token_id)
    for byte in raw:
        ids.append(tokenizer.encoder_bytes.get(bytes([byte]), tokenizer.unk_token_id))
    ids.append(tokenizer.eos_token_id)

    truncated = len(ids) > input_size
    if truncated:
        ids = ids[:input_size]
        ids[-1] = tokenizer.eos_token_id
    return ids, truncated


@torch.no_grad()
def batch_logprob(model, ids: torch.Tensor, pad_id: int, amp_dtype) -> torch.Tensor:
    """Natural-log P(sequence) for each right-padded row (pad targets masked)."""

    attn = (ids != pad_id).long()
    autocast = (
        torch.autocast(device_type=ids.device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else torch.autocast(device_type="cpu", enabled=False)
    )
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


@torch.no_grad()
def build_calibration(model, tokenizer, device, n, batch, input_size, amp_dtype) -> np.ndarray:
    """Sample N passwords from the model and return their natural-log probs."""

    prev_cache = model.config.use_cache
    model.config.use_cache = True
    logps = []
    produced = 0
    autocast = (
        torch.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else torch.autocast(device_type="cpu", enabled=False)
    )
    try:
        while produced < n:
            take = min(batch, n - produced)
            start = torch.full((take, 1), tokenizer.bos_token_id, dtype=torch.long, device=device)
            with autocast:
                gen = model.generate(
                    input_ids=start,
                    do_sample=True,
                    temperature=1.0,
                    top_p=1.0,
                    max_new_tokens=input_size - 1,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            if gen.shape[1] < input_size:
                pad = torch.full(
                    (gen.shape[0], input_size - gen.shape[1]),
                    tokenizer.pad_token_id, dtype=torch.long, device=device,
                )
                gen = torch.cat([gen, pad], dim=1)
            lp = batch_logprob(model, gen[:, :input_size], tokenizer.pad_token_id, amp_dtype)
            logps.append(lp.float().cpu().numpy())
            produced += take
            print("  calibration: {}/{}".format(produced, n), end="\r", file=sys.stderr)
    finally:
        model.config.use_cache = prev_cache
    print(" " * 40, end="\r", file=sys.stderr)
    return np.concatenate(logps)


@torch.no_grad()
def calibration_from_bin(model, bin_path, n, batch, input_size, pad_id, device, amp_dtype, seed=0):
    """Fast calibration: score real passwords from a packed .val.bin.

    Each row is already tokenized, so this is one *parallel* forward pass per
    batch (no autoregressive loop) — far faster on CPU than sampling. The samples
    come from the data distribution rather than the model's, a small bias that is
    fine for a strength meter (and arguably more interpretable, since it reflects
    the passwords people actually pick).
    """

    data = np.memmap(bin_path, dtype=np.uint8, mode="r")
    rows = data.shape[0] // input_size
    data = data[: rows * input_size].reshape(rows, input_size)
    n = min(n, rows)
    rng = np.random.default_rng(seed)
    idx = rng.choice(rows, size=n, replace=False) if n < rows else np.arange(rows)

    logps = []
    for i in range(0, n, batch):
        sel = idx[i : i + batch]
        ids = torch.from_numpy(np.asarray(data[sel])).to(torch.long).to(device)
        logps.append(batch_logprob(model, ids, pad_id, amp_dtype).float().cpu().numpy())
        print("  calibration (scoring): {}/{}".format(min(i + batch, n), n), end="\r", file=sys.stderr)
    print(" " * 40, end="\r", file=sys.stderr)
    return np.concatenate(logps)


def guess_log10(target_lp: float, calib_lp: np.ndarray) -> tuple:
    """Estimate log10(guess number) for a password with natural-log prob target_lp.

    guess number = #{passwords with prob >= target}, estimated by the unbiased
    Monte-Carlo sum (1/N) * sum_{s: p(s)>=p_t} 1/p(s) over model samples s.
    Returns (log10_guesses, bound) where bound is '', '>=' (under-estimate: the
    password is rarer than the whole calibration sample) or '<' (near the top).
    """

    n = calib_lp.size
    sel = calib_lp[calib_lp >= target_lp]
    if sel.size == 0:
        # More probable than every sample -> among the very first guesses.
        return 0.0, "<"
    # logsumexp(-sel) in a numerically stable way, then subtract log N.
    m = float((-sel).max())
    log_g = m + math.log(np.exp(-sel - m).sum()) - math.log(n)
    bound = ">=" if sel.size == n else ""
    return log_g / math.log(10.0), bound


STRENGTH_BANDS = [
    (3, "very weak"),
    (6, "weak"),
    (9, "moderate"),
    (12, "strong"),
    (float("inf"), "very strong"),
]


def strength_label(log10_guesses: float) -> str:
    for threshold, label in STRENGTH_BANDS:
        if log10_guesses < threshold:
            return label
    return "very strong"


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
        bits = -lp / math.log(2.0)
        entry = {"password": pw, "logprob": float(lp), "bits": bits, "truncated": truncated}
        if calib_lp is not None:
            g10, bound = guess_log10(float(lp), calib_lp)
            entry["log10_guesses"] = g10
            entry["bound"] = bound
            entry["label"] = strength_label(g10)
        results.append(entry)
    return results


def print_results(results, calib_lp):
    for r in results:
        line = "{:<28} bits={:6.2f}".format(_short(r["password"]), r["bits"])
        if calib_lp is not None:
            g = r["log10_guesses"]
            bound = r["bound"]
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Neural password strength meter.")
    parser.add_argument("passwords", nargs="*", help="Passwords to score ('-' reads stdin).")
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--vocabfile_path", default="./tokenizer/vocab.json")
    parser.add_argument("--input_size", type=int, default=27)
    parser.add_argument("--device", default=None, help="cuda / cpu (default: auto).")
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="bf16")
    parser.add_argument("--calib_samples", type=int, default=50_000,
                        help="Samples for the guess-number estimate (0 = bits only).")
    parser.add_argument("--calib_batch", type=int, default=4_096)
    parser.add_argument("--calib_cache", default=None,
                        help="Path to cache/reuse the calibration sample (.npy).")
    parser.add_argument("--calib_bin", default=None,
                        help="Packed *.val.bin to score for calibration instead of "
                             "generating (much faster on CPU).")
    parser.add_argument("--rebuild_calib", action="store_true")
    parser.add_argument("--threads", type=int, default=None,
                        help="torch CPU threads (default: torch's own default).")
    args = parser.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = None
    if device.type == "cuda" and args.precision != "fp32":
        amp_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16

    tokenizer = StreamingCharTokenizer(args.vocabfile_path)
    model = load_model(args.model_dir, device)

    calib_lp = None
    if args.calib_samples > 0:
        if args.calib_cache and os.path.isfile(args.calib_cache) and not args.rebuild_calib:
            calib_lp = np.load(args.calib_cache)
            print("Loaded calibration: {} samples from {}".format(calib_lp.size, args.calib_cache),
                  file=sys.stderr)
        elif args.calib_bin:
            print("Building calibration by scoring {} rows from {} ...".format(
                args.calib_samples, args.calib_bin), file=sys.stderr)
            calib_lp = calibration_from_bin(
                model, args.calib_bin, args.calib_samples, args.calib_batch,
                args.input_size, tokenizer.pad_token_id, device, amp_dtype)
            if args.calib_cache:
                np.save(args.calib_cache, calib_lp)
                print("Saved calibration to {}".format(args.calib_cache), file=sys.stderr)
        else:
            print("Building calibration ({} samples) by sampling from {} ...".format(
                args.calib_samples, args.model_dir), file=sys.stderr)
            calib_lp = build_calibration(
                model, tokenizer, device, args.calib_samples,
                args.calib_batch, args.input_size, amp_dtype)
            if args.calib_cache:
                np.save(args.calib_cache, calib_lp)
                print("Saved calibration to {}".format(args.calib_cache), file=sys.stderr)
        # Report the estimable range so users know the ceiling.
        gmin, _ = guess_log10(float(calib_lp.max()), calib_lp)
        gmax, _ = guess_log10(float(calib_lp.min()), calib_lp)
        print("Guess-number range estimable from this calibration: ~10^{:.1f} .. ~10^{:.1f}".format(
            gmin, gmax), file=sys.stderr)

    # Gather passwords: args, stdin (on '-'), or interactive.
    passwords = []
    for p in args.passwords:
        if p == "-":
            passwords.extend(line.rstrip("\n") for line in sys.stdin if line.strip())
        else:
            passwords.append(p)

    if passwords:
        results = score_passwords(passwords, model, tokenizer, device,
                                  args.input_size, amp_dtype, calib_lp)
        print_results(results, calib_lp)
        return

    # Interactive REPL.
    print("Enter a password to score (empty line or Ctrl-D to quit):", file=sys.stderr)
    try:
        while True:
            pw = input("> ")
            if pw == "":
                break
            results = score_passwords([pw], model, tokenizer, device,
                                      args.input_size, amp_dtype, calib_lp)
            print_results(results, calib_lp)
    except (EOFError, KeyboardInterrupt):
        print(file=sys.stderr)


if __name__ == "__main__":
    main()
