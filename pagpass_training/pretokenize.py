"""Offline pre-tokenizer: ``*-ready.txt`` -> packed ``uint8`` ``.bin`` shards.

Training normally tokenizes every row in Python inside the DataLoader. At batch
sizes of a few thousand and short sequences, that per-row Python work can starve
the GPU. This tool does the tokenization once, ahead of time, into a fixed-width
``uint8`` matrix that the trainer memory-maps and reads with zero Python cost.

Output (given ``--out_prefix PREFIX``):

    PREFIX.train.bin   n_train * input_size bytes (uint8), padded rows
    PREFIX.val.bin     n_val   * input_size bytes (uint8), padded rows
    PREFIX.meta.json   shape / dtype / split metadata

The train/val split reproduces the streaming trainer's contract exactly
(``crc32(line) % 1_000_000 < validation_rate * 1_000_000``) so switching a run
from the text path to the packed path does not move rows between splits.
"""

import argparse
import hashlib
import json
import os
import zlib
from multiprocessing import Pool
from typing import List, Optional, Tuple

from .tokenizer import StreamingCharTokenizer

_WORKER_TOKENIZER: Optional[StreamingCharTokenizer] = None
_WORKER_INPUT_SIZE = 0
_WORKER_PAD_ID = 0
_WORKER_VAL_THRESHOLD = 0


def _init_worker(vocab_path: str, input_size: int, validation_rate: float) -> None:
    global _WORKER_TOKENIZER, _WORKER_INPUT_SIZE, _WORKER_PAD_ID, _WORKER_VAL_THRESHOLD
    _WORKER_TOKENIZER = StreamingCharTokenizer(vocab_path)
    _WORKER_INPUT_SIZE = input_size
    _WORKER_PAD_ID = _WORKER_TOKENIZER.pad_token_id
    _WORKER_VAL_THRESHOLD = int(validation_rate * 1_000_000)


def _encode_chunk(lines: List[bytes]) -> Tuple[bytes, bytes]:
    tokenizer = _WORKER_TOKENIZER
    input_size = _WORKER_INPUT_SIZE
    pad_id = _WORKER_PAD_ID
    val_threshold = _WORKER_VAL_THRESHOLD
    assert tokenizer is not None

    train_rows = bytearray()
    val_rows = bytearray()
    for raw_line in lines:
        stripped = raw_line.strip(b" \r\n")
        if not stripped:
            continue
        ids = tokenizer.encode_bytes(raw_line, input_size)
        if len(ids) < input_size:
            ids = ids + [pad_id] * (input_size - len(ids))
        row = bytes(ids)
        if val_threshold > 0 and (zlib.crc32(raw_line) % 1_000_000) < val_threshold:
            val_rows += row
        else:
            train_rows += row
    return bytes(train_rows), bytes(val_rows)


def _iter_chunks(path: str, chunk_lines: int):
    chunk: List[bytes] = []
    with open(path, "rb") as handle:
        for line in handle:
            chunk.append(line)
            if len(chunk) >= chunk_lines:
                yield chunk
                chunk = []
    if chunk:
        yield chunk


def _vocab_sha1(vocab_path: str) -> str:
    with open(vocab_path, "rb") as handle:
        return hashlib.sha1(handle.read()).hexdigest()


def pretokenize(
    ready_path: str,
    vocab_path: str,
    out_prefix: str,
    input_size: int,
    validation_rate: float,
    workers: int,
    chunk_lines: int,
) -> dict:
    train_path = out_prefix + ".train.bin"
    val_path = out_prefix + ".val.bin"
    meta_path = out_prefix + ".meta.json"

    parent = os.path.dirname(out_prefix)
    if parent:
        os.makedirs(parent, exist_ok=True)

    tokenizer = StreamingCharTokenizer(vocab_path)
    n_train = 0
    n_val = 0

    with open(train_path, "wb") as train_out, open(val_path, "wb") as val_out:
        chunks = _iter_chunks(ready_path, chunk_lines)
        if workers > 1:
            pool = Pool(
                processes=workers,
                initializer=_init_worker,
                initargs=(vocab_path, input_size, validation_rate),
            )
            try:
                for train_bytes, val_bytes in pool.imap(_encode_chunk, chunks, chunksize=1):
                    train_out.write(train_bytes)
                    val_out.write(val_bytes)
                    n_train += len(train_bytes) // input_size
                    n_val += len(val_bytes) // input_size
            finally:
                pool.close()
                pool.join()
        else:
            _init_worker(vocab_path, input_size, validation_rate)
            for chunk in chunks:
                train_bytes, val_bytes = _encode_chunk(chunk)
                train_out.write(train_bytes)
                val_out.write(val_bytes)
                n_train += len(train_bytes) // input_size
                n_val += len(val_bytes) // input_size

    if n_val == 0:
        os.remove(val_path)

    meta = {
        "input_size": input_size,
        "dtype": "uint8",
        "pad_token_id": tokenizer.pad_token_id,
        "vocab_size": tokenizer.vocab_size,
        "vocab_sha1": _vocab_sha1(vocab_path),
        "validation_rate": validation_rate,
        "n_train": n_train,
        "n_val": n_val,
        "train_bin": os.path.basename(train_path),
        "val_bin": os.path.basename(val_path) if n_val else None,
    }
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready_path", type=str, required=True)
    parser.add_argument("--vocabfile_path", type=str, default="./tokenizer/vocab.json")
    parser.add_argument("--out_prefix", type=str, default=None)
    parser.add_argument("--input_size", type=int, default=27)
    parser.add_argument("--validation_rate", type=float, default=0.005)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--chunk_lines", type=int, default=131_072)
    args = parser.parse_args()

    out_prefix = args.out_prefix
    if out_prefix is None:
        base = args.ready_path
        for suffix in ("-ready.txt", ".txt"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
                break
        out_prefix = base

    meta = pretokenize(
        ready_path=args.ready_path,
        vocab_path=args.vocabfile_path,
        out_prefix=out_prefix,
        input_size=args.input_size,
        validation_rate=args.validation_rate,
        workers=args.workers,
        chunk_lines=args.chunk_lines,
    )
    print("Pretokenize done.")
    print("Train rows: {}".format(meta["n_train"]))
    print("Val rows: {}".format(meta["n_val"]))
    print("Output prefix: {}".format(out_prefix))


if __name__ == "__main__":
    main()
