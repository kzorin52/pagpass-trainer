import argparse
import math
import os
from typing import Dict, Optional

import torch
from transformers import GPT2Config

from .tokenizer import StreamingCharTokenizer

DEFAULT_INPUT_SIZE = 27
DEFAULT_EMBED_SIZE = 384
DEFAULT_LAYER_NUM = 12
DEFAULT_HEAD_NUM = 8


def move_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def causal_lm_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    label_smoothing: float,
    sample_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    # Upcast to fp32 for a numerically stable softmax (standard for LM loss).
    # `.float()` already yields a fresh contiguous buffer, so the previous
    # extra `.contiguous()` was a second, redundant copy of the logits.
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    token_loss = torch.nn.functional.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        ignore_index=-100,
        label_smoothing=label_smoothing,
        reduction="none",
    )
    token_loss = token_loss.view(shift_labels.shape)
    valid_tokens = shift_labels.ne(-100).float()
    if sample_weights is not None:
        weights = sample_weights.to(token_loss.device).float().view(-1, 1)
        token_loss = token_loss * weights
        valid_tokens = valid_tokens * weights
    return token_loss.sum() / valid_tokens.sum().clamp_min(1.0)


def lr_factor(step: int, args: argparse.Namespace) -> float:
    if args.lr_scheduler == "constant":
        return 1.0

    decay_steps = args.lr_decay_steps
    if decay_steps <= 0:
        decay_steps = args.max_steps
    if decay_steps <= 0:
        decay_steps = 50_000

    warmup_steps = min(args.warmup_steps, max(decay_steps - 1, 0))
    if warmup_steps > 0 and step < warmup_steps:
        return max((step + 1) / warmup_steps, 1e-8)

    if decay_steps <= warmup_steps:
        return args.lr_min_ratio

    progress = (step - warmup_steps) / (decay_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return args.lr_min_ratio + (1.0 - args.lr_min_ratio) * cosine


def make_scheduler(
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
) -> torch.optim.lr_scheduler.LambdaLR:
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: lr_factor(step, args),
    )


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    # Peel any combination of torch.compile (`_orig_mod`) and
    # DistributedDataParallel (`module`) wrappers to reach the base model.
    inner: torch.nn.Module = model
    for _ in range(4):
        orig = getattr(inner, "_orig_mod", None)
        if isinstance(orig, torch.nn.Module):
            inner = orig
            continue
        if isinstance(inner, torch.nn.parallel.DistributedDataParallel):
            inner = inner.module
            continue
        break
    return inner


def build_config(args: argparse.Namespace, tokenizer: StreamingCharTokenizer) -> GPT2Config:
    has_checkpoint_config = bool(
        args.resume_from and os.path.isfile(os.path.join(args.resume_from, "config.json"))
    )
    if has_checkpoint_config:
        config = GPT2Config.from_pretrained(args.resume_from)
    else:
        config = GPT2Config()

    config.vocab_size = tokenizer.vocab_size
    config.n_positions = args.input_size if args.input_size is not None else (
        config.n_positions if has_checkpoint_config else DEFAULT_INPUT_SIZE
    )
    config.n_embd = args.embed_size if args.embed_size is not None else (
        config.n_embd if has_checkpoint_config else DEFAULT_EMBED_SIZE
    )
    config.n_layer = args.layer_num if args.layer_num is not None else (
        config.n_layer if has_checkpoint_config else DEFAULT_LAYER_NUM
    )
    config.n_head = args.head_num if args.head_num is not None else (
        config.n_head if has_checkpoint_config else DEFAULT_HEAD_NUM
    )

    config.bos_token_id = tokenizer.bos_token_id
    config.eos_token_id = tokenizer.eos_token_id
    config.activation_function = "gelu_new"
    config.resid_pdrop = 0.1
    config.embd_pdrop = 0.1
    config.attn_pdrop = 0.1
    config.layer_norm_epsilon = 1e-5
    config.initializer_range = 0.02
    config.scale_attn_by_inverse_layer_idx = False
    config.reorder_and_upcast_attn = False
    config.loss_type = "ForCausalLM"
    # Use PyTorch scaled_dot_product_attention kernels instead of the Python
    # eager path. At this sequence length attention is not the bottleneck, but
    # SDPA still removes per-layer Python overhead and fuses the softmax.
    config._attn_implementation = os.environ.get("ATTN_IMPLEMENTATION", "sdpa")
    return config


def make_optimizer(
    model: torch.nn.Module,
    args: argparse.Namespace,
    device: torch.device,
) -> torch.optim.Optimizer:
    decay_params = []
    no_decay_params = []
    for name, param in unwrap_model(model).named_parameters():
        if not param.requires_grad:
            continue
        lowered = name.lower()
        if (
            param.ndim < 2
            or name.endswith(".bias")
            or "ln_" in lowered
            or "layernorm" in lowered
            or "layer_norm" in lowered
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": args.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    kwargs = {}
    if args.fused_adamw and device.type == "cuda":
        kwargs["fused"] = True
    try:
        return torch.optim.AdamW(
            param_groups,
            lr=args.learning_rate,
            betas=(args.adam_beta1, args.adam_beta2),
            eps=args.adam_eps,
            **kwargs,
        )
    except TypeError:
        kwargs.pop("fused", None)
        return torch.optim.AdamW(
            param_groups,
            lr=args.learning_rate,
            betas=(args.adam_beta1, args.adam_beta2),
            eps=args.adam_eps,
        )


def set_scheduler_position(
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    args: argparse.Namespace,
    step: int,
) -> None:
    scheduler.last_epoch = step
    factor = lr_factor(step, args)
    for group, base_lr in zip(optimizer.param_groups, scheduler.base_lrs):
        group["lr"] = base_lr * factor

