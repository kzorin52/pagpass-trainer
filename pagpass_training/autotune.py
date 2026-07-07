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
        "input_size": None,
        "embed_size": None,
        "layer_num": None,
        "head_num": None,
        "epoch_num": 1,
        "max_steps": 0,
        "batch_size": 512,
        "grad_accum_steps": 1,
        "learning_rate": 5e-4,
        "weight_decay": 0.01,
        "adam_beta1": 0.9,
        "adam_beta2": 0.95,
        "adam_eps": 1e-8,
        "fused_adamw": False,
        "lr_scheduler": "cosine",
        "warmup_steps": 1000,
        "lr_decay_steps": 0,
        "lr_min_ratio": 0.1,
        "max_grad_norm": 1.0,
        "label_smoothing": 0.01,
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
    if not hardware.cuda_available:
        return 256, 6, 4

    mem = hardware.gpu_mem_gib
    if profile == "throughput":
        if mem >= 20:
            return 384, 12, 8
        if mem >= 16:
            return 384, 8, 8
        return 256, 8, 4

    if profile == "quality":
        if mem >= 80:
            return 768, 16, 12
        if mem >= 48:
            return 640, 14, 10
        if mem >= 20:
            return 512, 12, 8
        if mem >= 16:
            return 384, 10, 8
        return 256, 8, 4

    if mem >= 80:
        return 640, 16, 10
    if mem >= 48:
        return 512, 14, 8
    if mem >= 20:
        return 384, 12, 8
    if mem >= 16:
        return 384, 8, 8
    return 256, 8, 4


def _choose_workers(hardware: HardwareProfile) -> int:
    cpu = hardware.cpu_count
    if not hardware.cuda_available:
        return max(1, min(4, cpu // 2))
    if cpu >= 96 and hardware.ram_gib >= 128:
        return 24
    if cpu >= 48:
        return 16
    if cpu >= 24:
        return 12
    if cpu >= 12:
        return 8
    return max(2, cpu // 2)


def _choose_shuffle_buffer(hardware: HardwareProfile, profile: str) -> int:
    ram = hardware.ram_gib
    if ram >= 192:
        return 524_288
    if ram >= 96 and profile == "throughput":
        return 524_288
    if ram >= 64:
        return 262_144
    if ram >= 32:
        return 131_072
    if ram >= 16:
        return 65_536
    return 32_768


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


def apply_auto_tuning(args: argparse.Namespace, device: torch.device) -> HardwareProfile:
    hardware = detect_hardware(device)

    if args.num_processer is not None and args.num_workers is None:
        args.num_workers = args.num_processer

    if not args.auto_tune:
        _manual_defaults(args)
        if args.fused_adamw is None:
            args.fused_adamw = False
        return hardware

    dataset_gib = _dataset_gib(args.dataset_path)
    has_checkpoint_config = bool(
        args.resume_from and os.path.isfile(os.path.join(args.resume_from, "config.json"))
    )
    if not has_checkpoint_config:
        embed_size, layer_num, head_num = _choose_arch(hardware, args.auto_profile)
        _set_if_auto(args, "input_size", 27)
        _set_if_auto(args, "embed_size", embed_size)
        _set_if_auto(args, "layer_num", layer_num)
        _set_if_auto(args, "head_num", head_num)

    effective_target = _target_effective_batch(hardware, args.auto_profile)
    assumed_embed_size = args.embed_size if args.embed_size is not None else 384
    micro_batch = _choose_micro_batch(hardware, assumed_embed_size, args.auto_profile)
    if args.batch_size is None:
        args.batch_size = micro_batch
    if args.grad_accum_steps is None:
        args.grad_accum_steps = max(1, math.ceil(effective_target / args.batch_size))

    if args.precision is None:
        if hardware.cuda_available and hardware.bf16_supported:
            args.precision = "bf16"
        elif hardware.cuda_available:
            args.precision = "fp16"
        else:
            args.precision = "fp32"

    _set_if_auto(args, "num_workers", _choose_workers(hardware))
    _set_if_auto(args, "eval_num_workers", 0)
    _set_if_auto(args, "epoch_num", 1)
    _set_if_auto(args, "max_steps", 50_000 if hardware.cuda_available else 5_000)
    _set_if_auto(args, "learning_rate", 2e-4)
    _set_if_auto(args, "weight_decay", 0.01)
    _set_if_auto(args, "adam_beta1", 0.9)
    _set_if_auto(args, "adam_beta2", 0.95)
    _set_if_auto(args, "adam_eps", 1e-8)
    _set_if_auto(args, "fused_adamw", hardware.cuda_available)
    _set_if_auto(args, "lr_scheduler", "cosine")
    _set_if_auto(args, "lr_decay_steps", args.max_steps)
    _set_if_auto(args, "warmup_steps", max(500, min(2_000, int(args.lr_decay_steps * 0.02))))
    _set_if_auto(args, "lr_min_ratio", 0.1)
    _set_if_auto(args, "max_grad_norm", 1.0)
    _set_if_auto(args, "label_smoothing", 0.01)
    _set_if_auto(args, "eval_label_smoothing", 0.0)
    _set_if_auto(args, "eval_step", 2_000)
    _set_if_auto(args, "eval_batches", 1_000 if dataset_gib >= 10 else 200)
    _set_if_auto(args, "save_step", 5_000)
    _set_if_auto(args, "early_stop", 6)
    _set_if_auto(args, "validation_rate", _choose_validation_rate(dataset_gib))
    _set_if_auto(args, "shuffle_buffer", _choose_shuffle_buffer(hardware, args.auto_profile))
    _set_if_auto(args, "prefetch_factor", 4)
    _set_if_auto(args, "save_total_limit", 2)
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


def format_tuned_args(args: argparse.Namespace) -> str:
    fields = [
        "auto_profile",
        "input_size",
        "embed_size",
        "layer_num",
        "head_num",
        "batch_size",
        "grad_accum_steps",
        "num_workers",
        "eval_num_workers",
        "precision",
        "learning_rate",
        "lr_scheduler",
        "warmup_steps",
        "lr_decay_steps",
        "max_steps",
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
    lines.append("effective_batch_size: {}".format(args.batch_size * args.grad_accum_steps))
    return "\n".join(lines)
