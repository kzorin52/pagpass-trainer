"""D&C-GEN: pattern-conditioned divide-and-conquer password generation.

This is the high-yield inference method from the PagPassGPT paper, reimplemented
for the modern architecture (Qwen3/Llama via ``AutoModelForCausalLM``). It exists
because free-sampling a generative password model wastes an enormous fraction of a
large guess budget re-drawing the same high-probability passwords. D&C-GEN spends
the budget deterministically instead.

Two ideas:

1. **Pattern conditioning.** Every training row is ``BOS <pattern> SEP <chars>
   EOS`` where the pattern is the char-class run-length code (``L6 N2`` = six
   letters then two digits). ``patterns.txt`` holds the real-world frequency of
   each pattern. We give each pattern a slice of the total budget proportional to
   its frequency, and generate only passwords of that pattern (a per-position
   class mask makes malformed samples impossible). This forces the guess list to
   cover the pattern space the way real leaks are distributed instead of letting
   sampling collapse onto a few dominant patterns.

2. **Beam enumeration within a pattern.** With budget ``g`` for a pattern we
   enumerate its ``g`` most probable passwords with a width-``g`` beam, grown one
   character at a time: batch-forward the whole beam, restrict the next token to
   the class the position demands, score every (prefix, candidate) pair, and keep
   the ``g`` highest-probability extensions (``torch.topk``). Every beam entry is
   a distinct token sequence, so this is deterministic and duplicate-free — unlike
   the paper's leaf sampling it never redraws a password, yielding ``g`` *unique*
   guesses from exactly one batched forward per character position (``L`` forwards
   for a length-``L`` pattern) instead of thousands of tiny ``generate`` calls.
   The most probable passwords come out first.

Because a password's pattern is a deterministic function of the password, two
different patterns can never yield the same password, so unique-guess accounting
is just the sum over patterns and hit-rate tracking only needs the set of test
passwords actually hit.

Run standalone:
    python -m pagpass_training.generate --model_dir ./model/best-step \\
        --pattern_path ./patterns.txt --num_guesses 10000000 \\
        --eval_val_bin ./dataset/hashmob-cleaned-Train.val.bin
    # or dump a guess list:
    python -m pagpass_training.generate --model_dir ./model/best-step \\
        --pattern_path ./patterns.txt --num_guesses 10000000 --output guesses/
"""

import argparse
import os
import shutil
import sys
import tempfile
import time
from contextlib import nullcontext
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch

from .progress import ProgressMeter, fmt_count
from .tokenizer import StreamingCharTokenizer

# Characters per class, for the brute-force ceiling (a pattern can produce at most
# this many distinct passwords): 52 letters, 10 digits, 32 symbols.
BRUTE = {"L": 52, "N": 10, "S": 32}


# --------------------------------------------------------------------------- #
# Vocab-derived class tables (no hardcoded id spans)
# --------------------------------------------------------------------------- #

def _char_class(ch: str) -> str:
    if ch.isascii() and ch.isalpha():
        return "L"
    if ch.isascii() and ch.isdigit():
        return "N"
    return "S"


def build_class_tables(tokenizer: StreamingCharTokenizer, device: torch.device):
    """Return (class_ids, char_decode).

    ``class_ids[k]`` is a LongTensor of the vocab ids of single-character tokens of
    class ``k``; ``char_decode[id]`` maps such an id back to its one character.
    """

    buckets: Dict[str, List[int]] = {"L": [], "N": [], "S": []}
    char_decode: Dict[int, str] = {}
    for tok, tid in tokenizer.encoder.items():
        if len(tok) == 1:
            k = _char_class(tok)
            buckets[k].append(tid)
            char_decode[tid] = tok
    class_ids = {
        k: torch.tensor(sorted(v), dtype=torch.long, device=device)
        for k, v in buckets.items()
    }
    return class_ids, char_decode


def encode_pattern(pattern: str, tokenizer: StreamingCharTokenizer) -> Tuple[List[int], List[str]]:
    """``"L6 N2"`` -> (prefix ids ``[BOS, L6, N2, SEP]``, per-position classes)."""

    prefix = [tokenizer.bos_token_id]
    types: List[str] = []
    for tok in pattern.split():
        prefix.append(tokenizer.encoder.get(tok, tokenizer.unk_token_id))
        types.extend([tok[0]] * int(tok[1:]))
    prefix.append(tokenizer.sep_token_id)
    return prefix, types


def brute_size(types: List[str]) -> int:
    total = 1
    for k in types:
        total *= BRUTE[k]
    return total


def pattern_length(pattern: str) -> int:
    """Character length a pattern expands to (sum of its run lengths)."""

    return sum(int(tok[1:]) for tok in pattern.split() if tok[1:].isdigit())


# --------------------------------------------------------------------------- #
# The generator: deterministic, fully-batched threshold enumeration
# --------------------------------------------------------------------------- #

class DcGenerator:
    def __init__(self, model, tokenizer, device, batch_size, amp_dtype,
                 temperature=1.0, max_frontier=0):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.batch_size = max(1, batch_size)
        self.amp_dtype = amp_dtype
        self.temperature = temperature if temperature and temperature > 0 else 1.0
        # Hard cap on the in-flight frontier so one high-budget pattern can't OOM
        # (0 = bounded by the budget alone, which the >=1/g threshold already
        # guarantees is <= g rows).
        self.max_frontier = max_frontier
        self.class_ids, self.char_decode = build_class_tables(tokenizer, device)
        # token id -> ascii byte, for vectorised decoding of the final frontier.
        self._byte_lut = np.zeros(model.config.vocab_size, dtype=np.uint8)
        for tid, ch in self.char_decode.items():
            self._byte_lut[tid] = ord(ch)

    def _autocast(self):
        if self.amp_dtype is not None:
            return torch.autocast("cuda", dtype=self.amp_dtype)
        return nullcontext()

    @torch.no_grad()
    def _next_logprobs(self, frontier: torch.Tensor, cls_ids: torch.Tensor) -> torch.Tensor:
        """Next-token log-probs over ``cls_ids`` for every frontier row.

        One (chunked) batched forward over the whole frontier — no KV cache and
        no ``generate`` call, because every row has the same length so a single
        forward yields all their next-token distributions at once.
        """

        out = torch.empty((frontier.size(0), cls_ids.numel()), device=self.device)
        for s in range(0, frontier.size(0), self.batch_size):
            chunk = frontier[s : s + self.batch_size]
            with self._autocast():
                logits = self.model(input_ids=chunk).logits[:, -1, :].float()
            if self.temperature != 1.0:
                logits = logits / self.temperature
            out[s : s + chunk.size(0)] = torch.log_softmax(logits, dim=-1)[:, cls_ids]
        return out

    @torch.no_grad()
    def generate_pattern(self, pattern: str, budget: int, progress=None) -> List[str]:
        """Return this pattern's top-``min(budget, space)`` passwords, best first.

        A width-``budget`` beam: at each character position we score every
        surviving prefix against every candidate of the required class and keep
        the ``budget`` highest-probability extensions (``torch.topk``). This is
        deterministic and duplicate-free — distinct beam entries are distinct
        token sequences — and unlike the paper's leaf sampling it never redraws a
        password, so it produces ``budget`` *unique* guesses with one batched
        forward per character position instead of thousands of ``generate`` calls.
        The high-probability passwords (the ones most likely to be real) come out
        first, so a truncated guess list keeps the best.
        """

        prefix, types = encode_pattern(pattern, self.tokenizer)
        budget = min(budget, brute_size(types))
        if budget <= 0 or not types:
            return []
        plen = len(prefix)
        width = min(self.max_frontier, budget) if self.max_frontier > 0 else budget

        frontier = torch.tensor([prefix], dtype=torch.long, device=self.device)
        cum_lp = torch.zeros(1, device=self.device)

        n_depth = len(types)
        for depth, cls in enumerate(types):
            cls_ids = self.class_ids[cls]                                # (C,)
            n_cls = cls_ids.numel()
            cand_lp = (cum_lp[:, None] + self._next_logprobs(frontier, cls_ids)).reshape(-1)
            k = min(width, cand_lp.numel())
            cum_lp, flat = torch.topk(cand_lp, k)                        # already sorted desc
            parent, child = flat // n_cls, flat % n_cls
            frontier = torch.cat([frontier[parent], cls_ids[child][:, None]], dim=1)
            if progress is not None:  # keep the caller's ETA bar live mid-pattern
                progress(depth + 1, n_depth, frontier.size(0))

        # topk left the final beam in descending-probability order already.
        chars = frontier[:, plen:].to("cpu", torch.int64).numpy()
        return [row.tobytes().decode("latin-1") for row in self._byte_lut[chars]]


# --------------------------------------------------------------------------- #
# Budget allocation over patterns
# --------------------------------------------------------------------------- #

def load_patterns(pattern_path: str) -> List[Tuple[str, float]]:
    out: List[Tuple[str, float]] = []
    with open(pattern_path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                parts = line.rsplit(None, 1)
            if len(parts) < 2:
                continue
            try:
                rate = float(parts[-1])
            except ValueError:
                continue
            pattern = parts[0].strip()
            if pattern:
                out.append((pattern, rate))
    return out


def allocate(patterns: List[Tuple[str, float]], total: int, threshold: int) -> List[Tuple[str, int]]:
    """Assign each pattern ``round(rate/Z * total)`` guesses, dropping tiny ones.

    ``threshold`` is the minimum guesses a pattern must receive to be generated at
    all (the paper uses 100). Rates are renormalized over the surviving patterns.
    """

    kept = [(p, r) for p, r in patterns if r * total >= threshold]
    z = sum(r for _, r in kept)
    if z <= 0:
        return []
    tasks = [(p, int(round(r / z * total))) for p, r in kept]
    return [(p, n) for p, n in tasks if n > 0]


# --------------------------------------------------------------------------- #
# Auto batch size for the frontier forward
# --------------------------------------------------------------------------- #

def auto_batch(model, input_size: int, device: torch.device) -> int:
    """Forward chunk size for the beam frontier (no grad, no KV cache).

    A single no-grad forward keeps only a couple of activation buffers live, so
    we can push a far larger batch than KV-cached generation allowed. Peak is
    ~``seq * hidden`` bf16 activations per row across a handful of buffers.
    """

    free, _ = torch.cuda.mem_get_info(device)
    cfg = model.config
    per_sample = input_size * cfg.hidden_size * 2 * 8  # ~8 live bf16 buffers/row
    batch = int(0.3 * free / max(1, per_sample))
    return max(1024, min(batch, 262_144))


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #

def load_model(model_dir: str, device: torch.device, dtype: Optional[torch.dtype] = None):
    from transformers import AutoModelForCausalLM
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()
    # Load weights straight in the compute dtype: fp32 checkpoints otherwise run
    # every matmul with a per-op bf16 cast and take twice the VRAM (which caps how
    # wide the beam can go). Casting the weights once up front avoids both.
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype)
    return model.to(device).eval()


def _amp_dtype(precision: str):
    if precision == "fp32":
        return None
    return torch.bfloat16 if precision == "bf16" else torch.float16


# --------------------------------------------------------------------------- #
# One worker: generate a slice of the pattern list on one GPU
# --------------------------------------------------------------------------- #

def run_tasks(gen: DcGenerator, tasks: List[Tuple[str, int]],
              test: Optional[Set[str]], out_file, tag: str = "",
              max_bytes: int = 0, planned_total: int = 0) -> Tuple[int, int]:
    """Generate all ``tasks``; return (unique_guesses, hits).

    Writes passwords to ``out_file`` if given; counts hits against ``test`` if
    given. Because patterns partition the password space, unique guesses is just
    the sum over patterns and hits never double-count across patterns. Stops early
    once ``max_bytes`` have been written (0 = no cap).

    Progress + ETA are driven by whichever target the run actually has: the byte
    cap for a size-bounded wordlist, otherwise the planned guess count. The bar is
    refreshed mid-pattern (per beam depth) so a slow head pattern never looks hung.
    """

    unique = 0
    hits = 0
    written = 0
    n_tasks = len(tasks)
    # ETA anchors on the real goal: bytes for a capped wordlist, else guesses.
    by_bytes = max_bytes > 0
    total = max_bytes if by_bytes else max(1, planned_total)
    meter = ProgressMeter(total, prefix=tag)
    done_patterns = [0]  # finished-pattern count (list so the closure can mutate it)

    def status(cur_pattern: str) -> str:
        # Lead with the quantity the % actually tracks, so the bar is unambiguous.
        if by_bytes:
            goal = "{:.2f}/{:.2f} GB".format(written / 1e9, max_bytes / 1e9)
        else:
            goal = "{}/{} guesses".format(fmt_count(unique), fmt_count(planned_total))
        rate = unique / max(1e-6, time.time() - meter.start)
        return "{} · {}/{} patterns · {}/s · {}".format(
            goal, done_patterns[0], n_tasks, fmt_count(rate), cur_pattern)

    for i, (pattern, budget) in enumerate(tasks):
        def on_depth(d, n, width, _p=pattern):  # live refresh during this pattern
            meter.update(written if by_bytes else unique,
                         extra=status("{} (d{}/{}, {} beam)".format(_p, d, n, fmt_count(width))))
        pws = gen.generate_pattern(pattern, budget, progress=on_depth)
        unique += len(pws)
        done_patterns[0] = i + 1
        if test is not None:
            hits += sum(1 for pw in pws if pw in test)
        if out_file is not None:
            chunk = "".join(pw + "\n" for pw in pws)  # vocab is ASCII -> len == bytes
            out_file.write(chunk)
            written += len(chunk)
        meter.update(written if by_bytes else unique, extra=status(pattern))
        if max_bytes and written >= max_bytes:
            meter.close(extra=status("size cap reached"))
            print("  {}reached {:.1f} GB at pattern {}/{}".format(
                tag, written / 1e9, i + 1, n_tasks), file=sys.stderr)
            return unique, hits
    meter.close(extra=status("done"))
    return unique, hits


def _worker(rank, world, arg_vars, tasks_all, out_dir):
    args = argparse.Namespace(**arg_vars)
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    tokenizer = StreamingCharTokenizer(args.vocabfile_path)
    amp = _amp_dtype(args.precision)
    model = load_model(args.model_dir, device, amp)
    if args.compile:
        # ~2.3x on the beam forward (this model is tiny, so it's launch-bound and
        # fuses well). Costs ~1-2 min of one-time recompiles for the beam's few
        # (batch, seq) shapes, so it only pays off on large runs. dynamic=True
        # keeps that shape set small.
        model = torch.compile(model, dynamic=True)
    batch = args.batch_size if args.batch_size > 0 else auto_batch(model, args.input_size, device)
    gen = DcGenerator(model, tokenizer, device, batch, amp, args.temperature, args.max_frontier)

    my_tasks = tasks_all[rank::world]
    test = None
    if args.eval_val_bin:
        from .evaluate_guessing import load_test_passwords
        test = load_test_passwords(args.eval_val_bin, tokenizer, args.input_size, args.test_max_rows)

    out_file = None
    if args.output:
        out_file = open(os.path.join(out_dir, "guesses_{}.txt".format(rank)), "w",
                        encoding="utf-8", errors="ignore")
    my_max_bytes = args.max_bytes // world if args.max_bytes > 0 else 0
    my_planned = sum(budget for _, budget in my_tasks)
    tag = "[gpu{}] ".format(rank) if world > 1 else ""
    try:
        unique, hits = run_tasks(gen, my_tasks, test, out_file, tag=tag,
                                 max_bytes=my_max_bytes, planned_total=my_planned)
    finally:
        if out_file is not None:
            out_file.close()
    np.save(os.path.join(out_dir, "stat_{}.npy".format(rank)),
            np.array([unique, hits, len(test) if test is not None else 0], dtype=np.int64))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description="D&C-GEN pattern-conditioned password generation.")
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--vocabfile_path", default="./tokenizer/vocab.json")
    parser.add_argument("--pattern_path", default="./patterns.txt")
    parser.add_argument("--input_size", type=int, default=27)
    parser.add_argument("--num_guesses", type=int, default=1_000_000, help="Total guess budget N.")
    parser.add_argument("--threshold", type=int, default=100,
                        help="Minimum guesses a pattern must receive to be generated.")
    parser.add_argument("--batch_size", type=int, default=0,
                        help="Frontier forward chunk size (0 = auto-tune to VRAM).")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Softmax temperature applied before the >=1/g keep test (1.0 = true probs).")
    parser.add_argument("--max_frontier", type=int, default=0,
                        help="Cap the in-flight frontier per pattern (0 = bounded by budget). "
                             "Lower it if a single huge-budget pattern OOMs.")
    parser.add_argument("--gpus", type=int, default=0, help="GPUs to use (0 = all visible; 1 = single).")
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="bf16")
    parser.add_argument("--compile", action="store_true",
                        help="torch.compile the model (~2.3x on the beam forward; ~1-2 min warmup, "
                             "so worth it only for large runs). Quantization does NOT help this small model.")
    parser.add_argument("--max_patterns", type=int, default=0, help="Cap patterns (0 = all); for quick tests.")
    parser.add_argument("--min_length", type=int, default=0, help="Keep only patterns >= this length (inclusive).")
    parser.add_argument("--max_length", type=int, default=0, help="Keep only patterns <= this length (0 = no cap).")
    parser.add_argument("--max_bytes", type=int, default=0,
                        help="Stop writing once the guess list reaches this many bytes (0 = no cap).")
    parser.add_argument("--output", default=None, help="Directory to write the guess list into.")
    parser.add_argument("--eval_val_bin", default=None, help="Packed *.val.bin: report hit rate instead of/along with writing.")
    parser.add_argument("--test_max_rows", type=int, default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        sys.exit("error: this tool requires a CUDA GPU.")

    patterns = load_patterns(args.pattern_path)
    if args.min_length or args.max_length:
        hi = args.max_length if args.max_length > 0 else 10 ** 9
        patterns = [(p, r) for p, r in patterns if args.min_length <= pattern_length(p) <= hi]
        print("Length filter [{}, {}]: {} patterns remain.".format(
            args.min_length, "inf" if args.max_length == 0 else args.max_length, len(patterns)),
            file=sys.stderr)
    if args.max_patterns > 0:
        patterns = patterns[: args.max_patterns]
    tasks = allocate(patterns, args.num_guesses, args.threshold)
    if not tasks:
        sys.exit("error: no pattern received >= {} guesses at N={}.".format(args.threshold, args.num_guesses))
    planned = sum(n for _, n in tasks)
    print("Patterns: {} kept (of {}), planned guesses ~{:,} (N={:,})".format(
        len(tasks), len(patterns), planned, args.num_guesses), file=sys.stderr)

    n_visible = torch.cuda.device_count()
    world = args.gpus if args.gpus > 0 else n_visible
    world = max(1, min(world, n_visible))

    out_dir = tempfile.mkdtemp(prefix="pgdcgen_")
    if args.output:
        os.makedirs(args.output, exist_ok=True)
    try:
        if world > 1:
            import torch.multiprocessing as mp
            print("Generating across {} GPUs ...".format(world), file=sys.stderr)
            mp.spawn(_worker, args=(world, vars(args), tasks, out_dir), nprocs=world, join=True)
        else:
            _worker(0, 1, vars(args), tasks, out_dir)

        stats = np.stack([np.load(os.path.join(out_dir, "stat_{}.npy".format(r))) for r in range(world)])
        unique = int(stats[:, 0].sum())
        hits = int(stats[:, 1].sum())
        test_size = int(stats[:, 2].max())

        if args.output:
            merged = os.path.join(args.output, "dcgen_guesses.txt")
            with open(merged, "w", encoding="utf-8", errors="ignore") as dst:
                for r in range(world):
                    shard = os.path.join(out_dir, "guesses_{}.txt".format(r))
                    if os.path.isfile(shard):
                        with open(shard, encoding="utf-8", errors="ignore") as src:
                            shutil.copyfileobj(src, dst)
            print("Wrote guess list -> {}".format(merged), file=sys.stderr)
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)

    print("\n=== D&C-GEN ===")
    print("Unique guesses generated: {:,}".format(unique))
    if test_size > 0:
        print("Test set unique passwords: {:,}".format(test_size))
        print("Hits: {:,}".format(hits))
        print("Hit rate (coverage): {:.4%}".format(hits / test_size))


if __name__ == "__main__":
    main()
