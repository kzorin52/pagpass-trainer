"""Task-native evaluation: password guessing coverage.

Cross-entropy is a proxy; what a password model is actually judged on is how many
held-out passwords it recovers within a guess budget. This module samples
passwords from the model, deduplicates them, and measures the fraction of a
held-out test set that the unique guesses cover.

Usable two ways:
  * ``guess_coverage(...)`` — called inside the training loop (small budget) to
    rank checkpoints by the real metric.
  * ``python -m pagpass_training.evaluate_guessing`` — standalone, larger budget,
    reports coverage at several guess counts.
"""

import argparse
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

import numpy as np
import torch

from .modeling import unwrap_model
from .tokenizer import StreamingCharTokenizer


def decode_password(token_ids: Sequence[int], tokenizer: StreamingCharTokenizer) -> Optional[str]:
    """Return the plaintext password (chars strictly after ``<SEP>``) or None.

    A sample is valid only if it contains a ``<SEP>`` and at least one character
    token before ``<EOS>``/``<PAD>``. Pattern tokens (before ``<SEP>``) are
    dropped; everything after is a single-character vocab entry.
    """

    sep = tokenizer.sep_token_id
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id
    bos = tokenizer.bos_token_id

    ids = list(token_ids)
    if sep not in ids:
        return None
    ids = ids[ids.index(sep) + 1:]
    chars: List[str] = []
    for tok in ids:
        if tok in (eos, pad, bos, sep):
            break
        piece = tokenizer.decoder.get(tok)
        if piece is None or len(piece) != 1:
            # Not a single-character token -> malformed sample.
            return None
        chars.append(piece)
    if not chars:
        return None
    return "".join(chars)


@torch.no_grad()
def sample_passwords(
    model,
    tokenizer: StreamingCharTokenizer,
    device: torch.device,
    num_samples: int,
    batch_size: int,
    input_size: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
    amp_dtype: Optional[torch.dtype] = None,
) -> Iterable[str]:
    """Yield decoded passwords sampled from the model (invalid samples skipped)."""

    base: Any = unwrap_model(model)  # HF model; typed Any so .config/.generate resolve
    was_training = base.training
    prev_cache = base.config.use_cache
    base.eval()
    base.config.use_cache = True

    autocast = (
        torch.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None and device.type == "cuda"
        else torch.autocast(device_type="cpu", enabled=False)
    )

    produced = 0
    try:
        while produced < num_samples:
            take = min(batch_size, num_samples - produced)
            start = torch.full((take, 1), tokenizer.bos_token_id, dtype=torch.long, device=device)
            with autocast:
                out = base.generate(
                    input_ids=start,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    max_new_tokens=input_size - 1,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            produced += take
            for row in out.tolist():
                pw = decode_password(row, tokenizer)
                if pw is not None:
                    yield pw
    finally:
        base.config.use_cache = prev_cache
        if was_training:
            base.train()


def load_test_passwords(
    val_bin_path: str,
    tokenizer: StreamingCharTokenizer,
    width: int,
    max_rows: Optional[int] = None,
) -> Set[str]:
    """Decode a packed ``.val.bin`` into a set of unique plaintext passwords."""

    data = np.memmap(val_bin_path, dtype=np.uint8, mode="r")
    n_rows = data.shape[0] // width
    if max_rows is not None:
        n_rows = min(n_rows, max_rows)
    data = data[: n_rows * width].reshape(n_rows, width)
    out: Set[str] = set()
    for row in data:
        pw = decode_password([int(t) for t in row], tokenizer)
        if pw is not None:
            out.add(pw)
    return out


def guess_coverage(
    model,
    tokenizer: StreamingCharTokenizer,
    device: torch.device,
    test_passwords: Set[str],
    num_samples: int,
    batch_size: int,
    input_size: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
    amp_dtype: Optional[torch.dtype] = None,
    thresholds: Sequence[int] = (),
) -> Dict[str, float]:
    """Sample ``num_samples`` guesses and measure coverage of ``test_passwords``.

    Returns coverage over all unique guesses plus, for each value in
    ``thresholds`` that is <= the number of unique guesses drawn, the coverage
    using only the first N unique guesses (generation order).
    """

    if not test_passwords:
        return {"coverage": 0.0, "unique": 0.0, "valid": 0.0, "samples": float(num_samples)}

    test = test_passwords
    seen: Dict[str, None] = {}
    hits_at: Dict[int, int] = {t: 0 for t in thresholds}
    running_hits = 0
    valid = 0
    for pw in sample_passwords(
        model, tokenizer, device, num_samples, batch_size, input_size,
        temperature=temperature, top_p=top_p, amp_dtype=amp_dtype,
    ):
        valid += 1
        if pw in seen:
            continue
        seen[pw] = None
        rank = len(seen)
        if pw in test:
            running_hits += 1
            for t in thresholds:
                if rank <= t:
                    hits_at[t] += 1

    unique = len(seen)
    result = {
        "coverage": running_hits / len(test),
        "unique": float(unique),
        "valid": valid / max(1, num_samples),
        "samples": float(num_samples),
        "test_size": float(len(test)),
    }
    for t in thresholds:
        if t <= unique:
            result["coverage@{}".format(t)] = hits_at[t] / len(test)
    return result


def _load_model_for_eval(model_dir: str, device: torch.device):
    from transformers import AutoModelForCausalLM
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()
    model = AutoModelForCausalLM.from_pretrained(model_dir)
    return model.to(device).eval()


def main() -> None:
    parser = argparse.ArgumentParser(description="Password guessing coverage evaluation.")
    parser.add_argument("--model_dir", required=True, help="A saved checkpoint dir (best-step/last-step).")
    parser.add_argument("--val_bin", required=True, help="Packed *.val.bin held-out set.")
    parser.add_argument("--vocabfile_path", default="./tokenizer/vocab.json")
    parser.add_argument("--input_size", type=int, default=27)
    parser.add_argument("--num_samples", type=int, default=1_000_000)
    parser.add_argument("--batch_size", type=int, default=4_096)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--test_max_rows", type=int, default=None)
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="bf16")
    parser.add_argument(
        "--thresholds",
        type=str,
        default="1000000,10000000,100000000",
        help="Comma-separated guess counts to report cumulative coverage at.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = None
    if device.type == "cuda" and args.precision != "fp32":
        amp_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16

    tokenizer = StreamingCharTokenizer(args.vocabfile_path)
    model = _load_model_for_eval(args.model_dir, device)
    test = load_test_passwords(args.val_bin, tokenizer, args.input_size, args.test_max_rows)
    thresholds = tuple(int(x) for x in args.thresholds.split(",") if x.strip())

    print("Test set unique passwords: {}".format(len(test)))
    print("Sampling {} guesses (batch {}, T={}, top_p={})...".format(
        args.num_samples, args.batch_size, args.temperature, args.top_p))
    result = guess_coverage(
        model, tokenizer, device, test,
        num_samples=args.num_samples, batch_size=args.batch_size,
        input_size=args.input_size, temperature=args.temperature, top_p=args.top_p,
        amp_dtype=amp_dtype, thresholds=thresholds,
    )
    print("Unique valid guesses: {:.0f} (valid rate {:.3f})".format(result["unique"], result["valid"]))
    print("Coverage (all unique guesses): {:.4%}".format(result["coverage"]))
    for t in thresholds:
        key = "coverage@{}".format(t)
        if key in result:
            print("Coverage @ {:>12,} guesses: {:.4%}".format(t, result[key]))
        else:
            print("Coverage @ {:>12,} guesses: n/a (only {:.0f} unique drawn)".format(t, result["unique"]))


if __name__ == "__main__":
    main()
