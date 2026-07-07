import argparse
import math
import os
from dataclasses import dataclass
from typing import Tuple

import torch


@dataclass
class HardwareProfile:
    cpu_count: int
    ram_gib: float
    cuda_available: bool
    gpu_name: str
    gpu_mem_gib: float
    bf16_supported: bool


def _system_ram_gib() -> float:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return pages * page_size / 1024**3
    except (AttributeError, OSError, ValueError):
        return 0.0


def detect_hardware(device: torch.device) -> HardwareProfile:
    cuda_available = device.type == "cuda" and torch.cuda.is_available()
    gpu_name = "none"
    gpu_mem_gib = 0.0
    bf16_supported = False
    if cuda_available:
        props = torch.cuda.get_device_properties(device)
        gpu_name = props.name
        gpu_mem_gib = props.total_memory / 1024**3
        try:
            bf16_supported = bool(torch.cuda.is_bf16_supported())
        except AttributeError:
            bf16_supported = False

    return HardwareProfile(
        cpu_count=os.cpu_count() or 1,
        ram_gib=_system_ram_gib(),
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        gpu_mem_gib=gpu_mem_gib,
        bf16_supported=bf16_supported,
    )


def _dataset_gib(path: str) -> float:
    try:
        return os.path.getsize(path) / 1024**3
    except OSError:
        return 0.0


def _set_if_auto(args: argparse.Namespace, name: str, value) -> None:
    if getattr(args, name) is None:
        setattr(args, name, value)


def _manual_defaults(args: argparse.Namespace) -> None:
    defaults = {
        "num_workers": 2,
        "eval_num_workers": 0,
        "arch": "qwen3",
        "input_size": None,
        "embed_size": None,
        "layer_num": None,
        "head_num": None,
        "kv_head_num": None,
        "intermediate_size": None,
        "rope_theta": 10_000.0,
        "dropout": 0.0,
        "tie_embeddings": False,
        "epoch_num": 1,
        "max_steps": 0,
        "batch_size": 512,
        "grad_accum_steps": 1,
        "optimizer": "muon",
        "learning_rate": 6e-4,
        "muon_lr": 0.02,
        "muon_momentum": 0.95,
        "weight_decay": 0.01,
        "adam_beta1": 0.9,
        "adam_beta2": 0.95,
        "adam_eps": 1e-8,
        "fused_adamw": False,
        "lr_scheduler": "wsd",
        "warmup_steps": 1000,
        "lr_decay_steps": 0,
        "lr_decay_frac": 0.2,
        "lr_min_ratio": 0.1,
        "max_grad_norm": 1.0,
        "label_smoothing": 0.0,
        "z_loss_coef": 1e-4,
        "logit_softcap": 0.0,
        "eval_label_smoothing": 0.0,
        "eval_step": 2000,
        "eval_batches": 100,
        "save_step": 6000,
        "early_stop": 0,
        "validation_rate": 0.001,
        "shuffle_buffer": 8192,
        "prefetch_factor": 4,
        "precision": "bf16",
        "save_total_limit": 1,
    }
    for name, value in defaults.items():
        _set_if_auto(args, name, value)


def _choose_arch(hardware: HardwareProfile, profile: str) -> Tuple[int, int, int]:
    # Returns (hidden, layers, heads). Head counts are picked so that
    # head_dim = hidden // heads == 64 across the board (RoPE/SDPA friendly).
    if not hardware.cuda_available:
        return 256, 6, 4

    mem = hardware.gpu_mem_gib
    if profile == "throughput":
        # Smaller/wider for max tokens/sec.
        if mem >= 20:
            return 512, 12, 8
        if mem >= 16:
            return 384, 10, 6
        return 320, 8, 5

    if profile == "quality":
        # Push capacity — this regime is underfit, so bigger usually wins.
        if mem >= 80:
            return 1024, 24, 16
        if mem >= 48:
            return 768, 20, 12
        if mem >= 20:
            return 640, 16, 10
        if mem >= 16:
            return 512, 12, 8
        return 384, 8, 6

    # balanced
    if mem >= 80:
        return 896, 20, 14
    if mem >= 48:
        return 768, 16, 12
    if mem >= 20:
        return 512, 16, 8
    if mem >= 16:
        return 448, 12, 7
    return 320, 8, 5


def _choose_workers(hardware: HardwareProfile, world_size: int) -> int:
    # On a multi-GPU node the ranks share the host CPUs, so size the DataLoader
    # worker pool against the per-rank core budget to avoid oversubscription.
    per_rank_cpu = max(1, hardware.cpu_count // max(1, world_size))
    if not hardware.cuda_available:
        return max(1, min(4, per_rank_cpu // 2))
    if per_rank_cpu >= 96 and hardware.ram_gib >= 128:
        return 24
    if per_rank_cpu >= 48:
        return 16
    if per_rank_cpu >= 24:
        return 12
    if per_rank_cpu >= 12:
        return 8
    return max(2, per_rank_cpu // 2)


def _choose_shuffle_buffer(hardware: HardwareProfile, profile: str, world_size: int) -> int:
    ram = hardware.ram_gib
    if ram >= 192:
        base = 524_288
    elif ram >= 96 and profile == "throughput":
        base = 524_288
    elif ram >= 64:
        base = 262_144
    elif ram >= 32:
        base = 131_072
    elif ram >= 16:
        base = 65_536
    else:
        base = 32_768
    # Every rank holds its own shuffle buffer in host RAM; split the budget.
    return max(8_192, base // max(1, world_size))


def _choose_micro_batch(hardware: HardwareProfile, embed_size: int, profile: str) -> int:
    if not hardware.cuda_available:
        return 64

    mem = hardware.gpu_mem_gib
    if mem >= 80:
        batch = 2_048 if embed_size <= 640 else 1_024
    elif mem >= 48:
        batch = 1_536 if embed_size <= 512 else 1_024
    elif mem >= 20:
        batch = 1_024 if embed_size <= 384 else 768
    elif mem >= 16:
        batch = 512
    else:
        batch = 256

    if profile == "throughput" and mem >= 24:
        batch = int(batch * 1.25)
    if profile == "quality" and embed_size >= 768:
        batch = min(batch, 1_024)
    return max(64, batch)


def _target_effective_batch(hardware: HardwareProfile, profile: str) -> int:
    if not hardware.cuda_available:
        return 1_024
    if profile == "throughput" and hardware.gpu_mem_gib >= 48:
        return 8_192
    return 4_096


def _choose_validation_rate(dataset_gib: float) -> float:
    if dataset_gib >= 10:
        return 0.002
    if dataset_gib >= 1:
        return 0.01
    return 0.05


def apply_auto_tuning(
    args: argparse.Namespace,
    device: torch.device,
    world_size: int = 1,
) -> HardwareProfile:
    hardware = detect_hardware(device)

    if not args.auto_tune:
        _manual_defaults(args)
        if args.fused_adamw is None:
            args.fused_adamw = False
        if args.compile_model is None:
            args.compile_model = False
        return hardware

    dataset_gib = _dataset_gib(args.dataset_path)
    has_checkpoint_config = bool(
        args.resume_from and os.path.isfile(os.path.join(args.resume_from, "config.json"))
    )
    _set_if_auto(args, "arch", "qwen3")
    _set_if_auto(args, "rope_theta", 10_000.0)
    _set_if_auto(args, "dropout", 0.0)
    if args.tie_embeddings is None:
        args.tie_embeddings = False
    if not has_checkpoint_config:
        embed_size, layer_num, head_num = _choose_arch(hardware, args.auto_profile)
        _set_if_auto(args, "input_size", 27)
        _set_if_auto(args, "embed_size", embed_size)
        _set_if_auto(args, "layer_num", layer_num)
        _set_if_auto(args, "head_num", head_num)
        _set_if_auto(args, "kv_head_num", args.head_num)
        # intermediate_size stays None here -> derived in build_config.

    effective_target = _target_effective_batch(hardware, args.auto_profile)
    assumed_embed_size = args.embed_size if args.embed_size is not None else 384
    micro_batch = _choose_micro_batch(hardware, assumed_embed_size, args.auto_profile)
    if args.batch_size is None:
        args.batch_size = micro_batch
    if args.grad_accum_steps is None:
        # The effective-batch target is global; every rank contributes
        # batch_size samples per optimizer step, so divide the accumulation
        # across the world to keep the global effective batch on target.
        denom = max(1, args.batch_size * max(1, world_size))
        args.grad_accum_steps = max(1, math.ceil(effective_target / denom))

    if args.precision is None:
        if hardware.cuda_available and hardware.bf16_supported:
            args.precision = "bf16"
        elif hardware.cuda_available:
            args.precision = "fp16"
        else:
            args.precision = "fp32"

    _set_if_auto(args, "num_workers", _choose_workers(hardware, world_size))
    _set_if_auto(args, "eval_num_workers", 0)
    _set_if_auto(args, "epoch_num", 1)
    _set_if_auto(args, "max_steps", 50_000 if hardware.cuda_available else 5_000)
    _set_if_auto(args, "optimizer", "muon")
    # AdamW LR here drives the embedding / LM-head / norm groups. Muon drives the
    # hidden weight matrices at its own (larger) LR; both follow the same schedule.
    _set_if_auto(args, "learning_rate", 6e-4)
    _set_if_auto(args, "muon_lr", 0.02)
    _set_if_auto(args, "muon_momentum", 0.95)
    _set_if_auto(args, "weight_decay", 0.01)
    _set_if_auto(args, "adam_beta1", 0.9)
    _set_if_auto(args, "adam_beta2", 0.95)
    _set_if_auto(args, "adam_eps", 1e-8)
    _set_if_auto(args, "fused_adamw", hardware.cuda_available)
    _set_if_auto(args, "lr_scheduler", "wsd")
    _set_if_auto(args, "lr_decay_steps", args.max_steps)
    _set_if_auto(args, "lr_decay_frac", 0.2)
    _set_if_auto(args, "warmup_steps", max(500, min(2_000, int(args.lr_decay_steps * 0.02))))
    _set_if_auto(args, "lr_min_ratio", 0.1)
    _set_if_auto(args, "max_grad_norm", 1.0)
    _set_if_auto(args, "label_smoothing", 0.0)
    _set_if_auto(args, "z_loss_coef", 1e-4)
    _set_if_auto(args, "logit_softcap", 0.0)
    _set_if_auto(args, "eval_label_smoothing", 0.0)
    _set_if_auto(args, "eval_step", 2_000)
    _set_if_auto(args, "eval_batches", 1_000 if dataset_gib >= 10 else 200)
    _set_if_auto(args, "save_step", 5_000)
    _set_if_auto(args, "early_stop", 6)
    _set_if_auto(args, "validation_rate", _choose_validation_rate(dataset_gib))
    _set_if_auto(
        args,
        "shuffle_buffer",
        _choose_shuffle_buffer(hardware, args.auto_profile, world_size),
    )
    _set_if_auto(args, "prefetch_factor", 4)
    _set_if_auto(args, "save_total_limit", 2)
    # torch.compile (CUDA-graph capture) is the single biggest win for this
    # short-sequence / large-batch regime, where kernel-launch overhead
    # dominates. Default it on for CUDA; disable with --no_compile.
    if args.compile_model is None:
        args.compile_model = hardware.cuda_available
    return hardware


def format_hardware(hardware: HardwareProfile) -> str:
    gpu = hardware.gpu_name
    if hardware.cuda_available:
        gpu = "{} ({:.1f} GiB)".format(hardware.gpu_name, hardware.gpu_mem_gib)
    return "CPU cores: {}, RAM: {:.1f} GiB, GPU: {}, bf16: {}".format(
        hardware.cpu_count,
        hardware.ram_gib,
        gpu,
        hardware.bf16_supported,
    )


def format_tuned_args(args: argparse.Namespace, world_size: int = 1) -> str:
    fields = [
        "auto_profile",
        "arch",
        "input_size",
        "embed_size",
        "layer_num",
        "head_num",
        "kv_head_num",
        "intermediate_size",
        "rope_theta",
        "dropout",
        "tie_embeddings",
        "batch_size",
        "grad_accum_steps",
        "num_workers",
        "eval_num_workers",
        "precision",
        "compile_model",
        "optimizer",
        "learning_rate",
        "muon_lr",
        "muon_momentum",
        "lr_scheduler",
        "lr_decay_frac",
        "warmup_steps",
        "lr_decay_steps",
        "max_steps",
        "label_smoothing",
        "z_loss_coef",
        "logit_softcap",
        "early_stop",
        "validation_rate",
        "eval_step",
        "eval_batches",
        "shuffle_buffer",
        "prefetch_factor",
        "save_step",
        "save_total_limit",
    ]
    lines = []
    for field in fields:
        lines.append("{}: {}".format(field, getattr(args, field)))
    lines.append("world_size: {}".format(world_size))
    per_rank = args.batch_size * args.grad_accum_steps
    lines.append("per_rank_batch_size: {}".format(per_rank))
    lines.append("effective_batch_size: {}".format(per_rank * max(1, world_size)))
    return "\n".join(lines)
