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

2. **Divide & conquer within a pattern.** With budget ``g`` for a pattern and a
   prefix built so far, we query the model for the next character's distribution
   (restricted to the pattern's class at that position), split ``g`` across the
   candidate characters in proportion to their probability, and recurse. Once a
   sub-budget drops to ``<= batch_size`` we stop dividing and free-sample that
   subtree in one batched ``generate`` call. This enumerates the high-probability
   region exactly once (no duplication) and only samples the low-probability tail.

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
from contextlib import nullcontext
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from transformers import LogitsProcessor, LogitsProcessorList

from .tokenizer import StreamingCharTokenizer

# Characters per class, for the brute-force ceiling (a pattern can produce at most
# this many distinct passwords): 52 letters, 10 digits, 32 symbols.
BRUTE = {"L": 52, "N": 10, "S": 32}
NEG = -1e30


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
# Per-position class mask for leaf sampling
# --------------------------------------------------------------------------- #

class _ClassMaskProcessor(LogitsProcessor):
    """Force each freshly generated token into the class its position demands.

    Position ``i`` after the prefix must be a character of ``types[i]``; this
    additively masks every other token to -inf, so ``generate`` can only emit
    valid, pattern-conforming characters (and never EOS/PAD early).
    """

    def __init__(self, base_len: int, types: List[str], class_mask: Dict[str, torch.Tensor]):
        self.base_len = base_len
        self.types = types
        self.class_mask = class_mask

    def __call__(self, input_ids, scores):  # type: ignore[override]
        pos = input_ids.shape[1] - self.base_len
        if 0 <= pos < len(self.types):
            return scores + self.class_mask[self.types[pos]]
        return scores


# --------------------------------------------------------------------------- #
# The generator
# --------------------------------------------------------------------------- #

class DcGenerator:
    def __init__(self, model, tokenizer, device, batch_size, amp_dtype, temperature=1.0):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.batch_size = batch_size
        self.amp_dtype = amp_dtype
        self.temperature = temperature
        self.class_ids, self.char_decode = build_class_tables(tokenizer, device)

        vocab = model.config.vocab_size
        self.class_mask: Dict[str, torch.Tensor] = {}
        for k, ids in self.class_ids.items():
            m = torch.full((vocab,), NEG, device=device)
            m[ids] = 0.0
            self.class_mask[k] = m

    def _autocast(self):
        if self.amp_dtype is not None:
            return torch.autocast("cuda", dtype=self.amp_dtype)
        return nullcontext()

    def _decode_chars(self, node: List[int], plen: int) -> str:
        return "".join(self.char_decode[t] for t in node[plen:])

    @torch.no_grad()
    def _last_logits(self, node: List[int]) -> torch.Tensor:
        x = torch.tensor(node, dtype=torch.long, device=self.device).unsqueeze(0)
        with self._autocast():
            logits = self.model(input_ids=x).logits
        return logits[0, -1, :].float()

    @torch.no_grad()
    def _directly_gen(self, node: List[int], remaining_types: List[str], gen_num: int,
                      char_start: int) -> Set[str]:
        """Free-sample ``gen_num`` completions of ``node`` (class-masked, deduped).

        ``node`` may already contain characters fixed by earlier splits; the whole
        password is the char span from ``char_start`` (just after ``SEP``) to the
        end, i.e. the already-fixed prefix chars *plus* the freshly sampled ones.
        """

        n_new = len(remaining_types)
        node_len = len(node)
        if n_new == 0:
            return {self._decode_chars(node, char_start)}
        start = torch.tensor(node, dtype=torch.long, device=self.device)
        start = start.unsqueeze(0).expand(gen_num, -1).contiguous()
        proc = LogitsProcessorList([_ClassMaskProcessor(node_len, remaining_types, self.class_mask)])
        with self._autocast():
            out = self.model.generate(
                input_ids=start,
                do_sample=True,
                temperature=self.temperature,
                top_p=1.0,
                min_new_tokens=n_new,
                max_new_tokens=n_new,
                logits_processor=proc,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        gen = out[:, char_start : node_len + n_new].tolist()
        return {"".join(self.char_decode[t] for t in row) for row in gen}

    @torch.no_grad()
    def generate_pattern(self, pattern: str, budget: int) -> Set[str]:
        """Divide-and-conquer generation for one pattern; returns unique passwords."""

        prefix, types = encode_pattern(pattern, self.tokenizer)
        budget = min(budget, brute_size(types))
        if budget <= 0:
            return set()
        plen = len(prefix)
        total_chars = len(types)
        results: Set[str] = set()
        stack: List[Tuple[List[int], int]] = [(prefix, budget)]
        carry = 0  # budget left over from under-producing / deterministic leaves

        while stack:
            node, gnum = stack.pop()
            depth = len(node) - plen

            if depth == total_chars:  # fully enumerated -> one deterministic password
                results.add(self._decode_chars(node, plen))
                carry = gnum - 1
                continue

            gnum += carry
            carry = 0
            if gnum <= 0:
                continue

            if gnum <= self.batch_size:  # small subtree -> just sample it
                pws = self._directly_gen(node, types[depth:], gnum, plen)
                results |= pws
                carry = gnum - len(pws)
                continue

            # Split one position: divide budget across this position's characters
            # in proportion to model probability (restricted to the pattern class).
            logits = self._last_logits(node)
            ids = self.class_ids[types[depth]]
            probs = torch.softmax(logits[ids], dim=-1)
            alloc = probs * gnum
            keep = alloc >= 1.0
            if not bool(keep.any()):
                keep[torch.argmax(probs)] = True
            kids = ids[keep]
            kprob = probs[keep]
            kprob = kprob / kprob.sum()
            kalloc = (kprob * gnum).tolist()
            kids_list = kids.tolist()
            # Push ascending so the highest-probability child is popped first.
            order = sorted(range(len(kids_list)), key=lambda j: kalloc[j])
            for j in order:
                child_num = int(kalloc[j])
                if child_num > 0:
                    stack.append((node + [kids_list[j]], child_num))
        return results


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
# Auto batch size for leaf sampling
# --------------------------------------------------------------------------- #

def auto_batch(model, input_size: int, device: torch.device) -> int:
    free, _ = torch.cuda.mem_get_info(device)
    cfg = model.config
    n_kv = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    # KV cache (bf16) dominates generation: 2 * layers * n_kv * head_dim * seq.
    per_sample = 2 * cfg.num_hidden_layers * n_kv * head_dim * input_size * 2
    batch = int(0.3 * free / max(1, per_sample))
    return max(256, min(batch, 131_072))


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #

def load_model(model_dir: str, device: torch.device):
    from transformers import AutoModelForCausalLM
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()
    model = AutoModelForCausalLM.from_pretrained(model_dir)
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
              max_bytes: int = 0) -> Tuple[int, int]:
    """Generate all ``tasks``; return (unique_guesses, hits).

    Writes passwords to ``out_file`` if given; counts hits against ``test`` if
    given. Because patterns partition the password space, unique guesses is just
    the sum over patterns and hits never double-count across patterns. Stops early
    once ``max_bytes`` have been written (0 = no cap).
    """

    unique = 0
    hits = 0
    written = 0
    n_tasks = len(tasks)
    for i, (pattern, budget) in enumerate(tasks):
        pws = gen.generate_pattern(pattern, budget)
        unique += len(pws)
        if test is not None:
            hits += sum(1 for pw in pws if pw in test)
        if out_file is not None:
            chunk = "".join(pw + "\n" for pw in pws)  # vocab is ASCII -> len == bytes
            out_file.write(chunk)
            written += len(chunk)
        if (i + 1) % 50 == 0 or i + 1 == n_tasks:
            print("  {}patterns {}/{}  unique={:,}  hits={:,}  {:.1f} GB".format(
                tag, i + 1, n_tasks, unique, hits, written / 1e9), end="\r", file=sys.stderr)
        if max_bytes and written >= max_bytes:
            print("  {}reached size cap ({:.1f} GB) at pattern {}/{}          ".format(
                tag, written / 1e9, i + 1, n_tasks), file=sys.stderr)
            break
    print(" " * 72, end="\r", file=sys.stderr)
    return unique, hits


def _worker(rank, world, arg_vars, tasks_all, out_dir):
    args = argparse.Namespace(**arg_vars)
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    tokenizer = StreamingCharTokenizer(args.vocabfile_path)
    model = load_model(args.model_dir, device)
    batch = args.batch_size if args.batch_size > 0 else auto_batch(model, args.input_size, device)
    gen = DcGenerator(model, tokenizer, device, batch, _amp_dtype(args.precision), args.temperature)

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
    try:
        unique, hits = run_tasks(gen, my_tasks, test, out_file, tag="[gpu{}] ".format(rank),
                                 max_bytes=my_max_bytes)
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
                        help="Leaf-sampling batch (0 = auto-tune to VRAM).")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Sampling temperature for leaf subtrees (splits always use true probs).")
    parser.add_argument("--gpus", type=int, default=0, help="GPUs to use (0 = all visible; 1 = single).")
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="bf16")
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
