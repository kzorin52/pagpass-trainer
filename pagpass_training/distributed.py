"""Minimal, dependency-free distributed helpers.

The trainer runs identically whether launched as a single process or under
``torchrun``.  When ``torchrun`` (or any launcher that exports the standard
``RANK`` / ``WORLD_SIZE`` / ``LOCAL_RANK`` environment variables) starts more
than one process, :func:`setup_distributed` initialises a process group and
every rank drives its own GPU.  With a single process everything degrades to
the previous single-GPU behaviour and no process group is created.
"""

import os
from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist


@dataclass
class DistInfo:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    backend: Optional[str]

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def setup_distributed() -> DistInfo:
    """Initialise the process group from launcher environment variables.

    Returns a :class:`DistInfo` describing this process.  Safe to call when no
    launcher variables are present: it then reports a single, non-distributed
    rank.
    """

    world_size = _env_int("WORLD_SIZE", 1)
    rank = _env_int("RANK", 0)
    local_rank = _env_int("LOCAL_RANK", 0)

    cuda_available = torch.cuda.is_available()
    if cuda_available:
        # Guard against a mis-set LOCAL_RANK on boxes with fewer visible GPUs.
        local_rank = local_rank % max(1, torch.cuda.device_count())
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    if world_size <= 1:
        if cuda_available:
            torch.cuda.set_device(device)
        return DistInfo(rank=0, local_rank=local_rank, world_size=1, device=device, backend=None)

    # Prefer NCCL on GPU, fall back to gloo (CPU-only or forced via env).
    backend = os.environ.get("DIST_BACKEND")
    if backend is None:
        backend = "nccl" if cuda_available else "gloo"

    if cuda_available:
        torch.cuda.set_device(device)

    if not dist.is_initialized():
        dist.init_process_group(backend=backend, init_method="env://")

    return DistInfo(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
        backend=backend,
    )


def barrier(info: DistInfo) -> None:
    if info.is_distributed and dist.is_initialized():
        if info.backend == "nccl":
            dist.barrier(device_ids=[info.local_rank])
        else:
            dist.barrier()


def reduce_mean(value: float, info: DistInfo) -> float:
    """Average a scalar across all ranks (no-op when not distributed)."""

    if not info.is_distributed or not dist.is_initialized():
        return value
    tensor = torch.tensor([value], dtype=torch.float64, device=info.device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return float(tensor.item() / info.world_size)


def reduce_loss_count(loss_sum: float, count: float, info: DistInfo):
    """Sum a (loss_sum, count) pair across ranks so eval is one global mean.

    Every rank calls this unconditionally, so the reduced count is identical
    everywhere and the "no data" decision can never diverge between ranks.
    """

    if not info.is_distributed or not dist.is_initialized():
        return loss_sum, count
    tensor = torch.tensor([loss_sum, count], dtype=torch.float64, device=info.device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return float(tensor[0].item()), float(tensor[1].item())


def all_ranks_alive(alive: int, info: DistInfo) -> bool:
    """Return True only while every rank still has data to feed.

    Used to end an epoch in lockstep: as soon as any rank's loader is exhausted
    all ranks stop together, avoiding the classic DDP hang where one rank waits
    on a gradient all-reduce that a finished peer will never issue.
    """

    if not info.is_distributed or not dist.is_initialized():
        return bool(alive)
    tensor = torch.tensor([alive], dtype=torch.long, device=info.device)
    dist.all_reduce(tensor, op=dist.ReduceOp.MIN)
    return bool(tensor.item())


def cleanup_distributed(info: DistInfo) -> None:
    if info.is_distributed and dist.is_initialized():
        dist.destroy_process_group()
