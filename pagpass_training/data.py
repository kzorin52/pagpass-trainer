import argparse
import os
import random
import re
import zlib
from typing import Dict, Iterator, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from .tokenizer import StreamingCharTokenizer


def is_packed_dataset(path: str) -> bool:
    return path.endswith(".bin")


def _global_worker(rank: int, world_size: int):
    """Return this data worker's global id/count across all ranks and workers.

    Each (rank, DataLoader-worker) pair becomes one of ``world_size * num_workers``
    disjoint shards, so no row is ever seen by two GPUs (or two workers).
    """

    worker = get_worker_info()
    local_id = worker.id if worker else 0
    local_count = worker.num_workers if worker else 1
    global_id = rank * local_count + local_id
    global_count = world_size * local_count
    return global_id, global_count, local_id, local_count


class ReadyTextDataset(IterableDataset):
    """Streams the text ``*-ready.txt`` file, tokenizing on the fly.

    The file is split into ``world_size * num_workers`` contiguous byte ranges;
    each (rank, worker) owns exactly one range, so every GPU streams a distinct
    slice of the corpus.
    """

    def __init__(
        self,
        dataset_path: str,
        split: str,
        validation_rate: float,
        shuffle_buffer: int,
        random_seed: int,
        rank: int = 0,
        world_size: int = 1,
        epoch: int = 0,
    ):
        self.dataset_path = dataset_path
        self.split = split
        self.validation_threshold = int(validation_rate * 1_000_000)
        self.shuffle_buffer = shuffle_buffer
        self.random_seed = random_seed
        self.rank = rank
        self.world_size = world_size
        self.epoch = epoch

    def __iter__(self) -> Iterator[bytes]:
        global_id, global_count, _, _ = _global_worker(self.rank, self.world_size)
        rng = random.Random(self.random_seed + self.epoch * 1_000_003 + global_id)
        buffer: List[bytes] = []
        start, end = self._worker_byte_range(global_id, global_count)

        with open(self.dataset_path, "rb") as handle:
            handle.seek(start)
            if start > 0:
                handle.readline()

            while handle.tell() < end:
                raw_line = handle.readline()
                if not raw_line:
                    break
                if not self._belongs_to_split(raw_line):
                    continue

                if self.shuffle_buffer <= 1:
                    yield raw_line
                    continue

                buffer.append(raw_line)
                if len(buffer) >= self.shuffle_buffer:
                    idx = rng.randrange(len(buffer))
                    yield buffer.pop(idx)

        while buffer:
            idx = rng.randrange(len(buffer))
            yield buffer.pop(idx)

    def _worker_byte_range(self, global_id: int, global_count: int):
        file_size = os.path.getsize(self.dataset_path)
        start = file_size * global_id // global_count
        end = file_size * (global_id + 1) // global_count
        return start, end

    def _belongs_to_split(self, line: bytes) -> bool:
        if self.validation_threshold <= 0:
            return self.split == "train"

        value = zlib.crc32(line) % 1_000_000
        is_validation = value < self.validation_threshold
        return is_validation if self.split == "eval" else not is_validation


class PackedTokenDataset(IterableDataset):
    """Streams rows from a memory-mapped, pre-tokenized ``uint8`` matrix.

    The file is ``n_rows * width`` bytes; each row is one already-tokenized
    sample padded to ``width`` with ``pad_token_id``. This removes all Python
    tokenization from the training hot path — the collator only stacks rows and
    derives the attention mask/labels with vectorized tensor ops.

    Each rank owns an equal, contiguous block of ``n_rows // world_size`` rows,
    guaranteeing identical per-rank step counts (so DDP never hangs at the end
    of an epoch). Workers within a rank stride over that block.
    """

    def __init__(
        self,
        bin_path: str,
        width: int,
        shuffle: bool,
        random_seed: int,
        rank: int = 0,
        world_size: int = 1,
        epoch: int = 0,
    ):
        self.bin_path = bin_path
        self.width = width
        self.shuffle = shuffle
        self.random_seed = random_seed
        self.rank = rank
        self.world_size = world_size
        self.epoch = epoch

    def num_rows(self) -> int:
        return os.path.getsize(self.bin_path) // self.width

    def __iter__(self) -> Iterator[np.ndarray]:
        global_id, _, local_id, local_count = _global_worker(self.rank, self.world_size)
        data = np.memmap(self.bin_path, dtype=np.uint8, mode="r")
        n_rows = data.shape[0] // self.width
        data = data[: n_rows * self.width].reshape(n_rows, self.width)

        per_rank = n_rows // self.world_size
        rank_start = self.rank * per_rank
        rank_end = rank_start + per_rank
        indices = np.arange(rank_start + local_id, rank_end, local_count)

        if self.shuffle:
            rng = np.random.default_rng(self.random_seed + self.epoch * 1_000_003 + global_id)
            rng.shuffle(indices)

        for row_index in indices:
            yield data[row_index]


class TokenizingCollator:
    def __init__(
        self,
        tokenizer: StreamingCharTokenizer,
        input_size: int,
        pattern_weights: Optional[Dict[bytes, float]] = None,
    ):
        self.tokenizer = tokenizer
        self.input_size = input_size
        self.pattern_weights = pattern_weights or {}

    def __call__(self, rows: Sequence[bytes]) -> Dict[str, torch.Tensor]:
        batch_size = len(rows)
        input_ids = torch.full(
            (batch_size, self.input_size),
            self.tokenizer.pad_token_id,
            dtype=torch.long,
        )
        attention_mask = torch.zeros((batch_size, self.input_size), dtype=torch.long)
        labels = torch.full((batch_size, self.input_size), -100, dtype=torch.long)
        sample_weights = torch.ones(batch_size, dtype=torch.float32)

        for row_idx, raw_line in enumerate(rows):
            ids = self.tokenizer.encode_bytes(raw_line, self.input_size)
            length = len(ids)
            input_ids[row_idx, :length] = torch.tensor(ids, dtype=torch.long)
            attention_mask[row_idx, :length] = 1
            labels[row_idx, :length] = input_ids[row_idx, :length]
            if self.pattern_weights:
                pattern = raw_line.split(b" <SEP> ", 1)[0].strip()
                sample_weights[row_idx] = self.pattern_weights.get(pattern, 1.0)

        batch = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        if self.pattern_weights:
            batch["sample_weights"] = sample_weights
        return batch


class PackedCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, rows: Sequence[np.ndarray]) -> Dict[str, torch.Tensor]:
        arr = np.stack(rows)
        input_ids = torch.from_numpy(arr).to(torch.long)
        attention_mask = (input_ids != self.pad_token_id).to(torch.long)
        labels = input_ids.masked_fill(attention_mask == 0, -100)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def load_pattern_weights(args: argparse.Namespace) -> Dict[bytes, float]:
    if not args.pattern_weight_path or args.pattern_weight_alpha <= 0:
        return {}

    raw_weights = {}
    weighted_mean = 0.0
    with open(args.pattern_weight_path, "r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            line = line.strip()
            if not line or "\t" not in line:
                continue
            pattern, rate_text = line.rsplit("\t", 1)
            try:
                rate = float(rate_text)
            except ValueError:
                continue
            if rate <= 0:
                continue
            weight = rate ** (-args.pattern_weight_alpha)
            weight = min(max(weight, args.pattern_weight_min), args.pattern_weight_max)
            raw_weights[pattern.encode("ascii")] = weight
            weighted_mean += rate * weight

    if not raw_weights or weighted_mean <= 0:
        return raw_weights
    return {pattern: weight / weighted_mean for pattern, weight in raw_weights.items()}


def _packed_eval_path(train_bin_path: str) -> str:
    if train_bin_path.endswith(".train.bin"):
        return re.sub(r"\.train\.bin$", ".val.bin", train_bin_path)
    return train_bin_path[:-4] + ".val.bin"


def make_loader(
    dataset_path: str,
    tokenizer: StreamingCharTokenizer,
    args: argparse.Namespace,
    split: str,
    pattern_weights: Optional[Dict[bytes, float]] = None,
    rank: int = 0,
    world_size: int = 1,
    epoch: int = 0,
) -> Optional[DataLoader]:
    num_workers = args.num_workers if split == "train" else args.eval_num_workers
    prefetch_factor = args.prefetch_factor if num_workers > 0 else None
    # Fixed batch shapes keep torch.compile / cudnn.benchmark on a single graph.
    drop_last = split == "train"

    if is_packed_dataset(dataset_path):
        bin_path = dataset_path
        if split == "eval":
            bin_path = _packed_eval_path(dataset_path)
            if not os.path.isfile(bin_path):
                return None
        dataset = PackedTokenDataset(
            bin_path=bin_path,
            width=args.input_size,
            shuffle=(split == "train"),
            random_seed=args.random_seed,
            rank=rank,
            world_size=world_size,
            epoch=epoch,
        )
        collate_fn = PackedCollator(tokenizer.pad_token_id)
    else:
        dataset = ReadyTextDataset(
            dataset_path=dataset_path,
            split=split,
            validation_rate=args.validation_rate,
            shuffle_buffer=args.shuffle_buffer if split == "train" else 0,
            random_seed=args.random_seed,
            rank=rank,
            world_size=world_size,
            epoch=epoch,
        )
        collate_fn = TokenizingCollator(
            tokenizer,
            args.input_size,
            pattern_weights if split == "train" else None,
        )

    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(split == "train" and num_workers > 0),
        prefetch_factor=prefetch_factor,
        drop_last=drop_last,
        collate_fn=collate_fn,
    )
