import argparse
import os
import random
import zlib
from typing import Dict, Iterable, List, Optional, Sequence

import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from .tokenizer import StreamingCharTokenizer


class ReadyTextDataset(IterableDataset):
    def __init__(
        self,
        dataset_path: str,
        split: str,
        validation_rate: float,
        shuffle_buffer: int,
        random_seed: int,
    ):
        self.dataset_path = dataset_path
        self.split = split
        self.validation_threshold = int(validation_rate * 1_000_000)
        self.shuffle_buffer = shuffle_buffer
        self.random_seed = random_seed

    def __iter__(self) -> Iterable[bytes]:
        worker = get_worker_info()
        worker_id = worker.id if worker else 0
        worker_count = worker.num_workers if worker else 1
        rng = random.Random(self.random_seed + worker_id)
        buffer: List[bytes] = []
        start, end = self._worker_byte_range(worker_id, worker_count)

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

    def _worker_byte_range(self, worker_id: int, worker_count: int):
        file_size = os.path.getsize(self.dataset_path)
        start = file_size * worker_id // worker_count
        end = file_size * (worker_id + 1) // worker_count
        return start, end

    def _belongs_to_split(self, line: bytes) -> bool:
        if self.validation_threshold <= 0:
            return self.split == "train"

        value = zlib.crc32(line) % 1_000_000
        is_validation = value < self.validation_threshold
        return is_validation if self.split == "eval" else not is_validation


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


def make_loader(
    dataset_path: str,
    tokenizer: StreamingCharTokenizer,
    args: argparse.Namespace,
    split: str,
    pattern_weights: Optional[Dict[bytes, float]] = None,
) -> DataLoader:
    num_workers = args.num_workers if split == "train" else args.eval_num_workers
    prefetch_factor = args.prefetch_factor if num_workers > 0 else None
    dataset = ReadyTextDataset(
        dataset_path=dataset_path,
        split=split,
        validation_rate=args.validation_rate,
        shuffle_buffer=args.shuffle_buffer if split == "train" else 0,
        random_seed=args.random_seed,
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(split == "train" and num_workers > 0),
        prefetch_factor=prefetch_factor,
        collate_fn=TokenizingCollator(
            tokenizer,
            args.input_size,
            pattern_weights if split == "train" else None,
        ),
    )

