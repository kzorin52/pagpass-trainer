"""Model, loss, optimizer and LR-schedule construction.

Fresh-start architecture: a modern decoder-only transformer (Qwen3/Llama family)
with RoPE, RMSNorm, SwiGLU MLP and QK-norm. There is deliberately no GPT-2 path
and no backward compatibility with the old learned-positional checkpoints.
"""

import argparse
import math
import os
from typing import List, Optional, Tuple

import torch
from transformers import AutoConfig, AutoModelForCausalLM, LlamaConfig, Qwen3Config

from .optim import CombinedOptimizer, Muon
from .tokenizer import StreamingCharTokenizer

# Modern defaults (a single 24 GB GPU sweet spot). All head counts are chosen so
# head_dim = hidden // heads stays a multiple of 8 (SDPA/RoPE friendly).
DEFAULT_INPUT_SIZE = 27
DEFAULT_EMBED_SIZE = 512
DEFAULT_LAYER_NUM = 16
DEFAULT_HEAD_NUM = 8
DEFAULT_ROPE_THETA = 10_000.0


def move_batch(batch, device: torch.device):
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def default_intermediate_size(hidden: int) -> int:
    """SwiGLU FFN width ~= 8/3 * hidden, rounded to a multiple of 128."""

    raw = hidden * 8 / 3
    return int(round(raw / 128)) * 128


def lm_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    label_smoothing: float = 0.0,
    sample_weights: Optional[torch.Tensor] = None,
    z_loss_coef: float = 0.0,
    logit_softcap: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(loss, ce, zloss)``.

    ``loss`` is the optimization target (CE at ``label_smoothing`` plus an
    optional z-loss). ``ce`` is the mean cross-entropy at the same smoothing
    (with the default ``label_smoothing=0`` this is the true per-token CE we
    report), and ``zloss`` is the mean squared log-partition — both detached and
    returned for logging / evaluation.
    """

    # Upcast to fp32 for a numerically stable softmax (standard for LM loss).
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    if logit_softcap and logit_softcap > 0:
        shift_logits = logit_softcap * torch.tanh(shift_logits / logit_softcap)

    flat_logits = shift_logits.reshape(-1, shift_logits.size(-1))
    flat_labels = shift_labels.reshape(-1)
    token_ce = torch.nn.functional.cross_entropy(
        flat_logits,
        flat_labels,
        ignore_index=-100,
        label_smoothing=label_smoothing,
        reduction="none",
    ).view(shift_labels.shape)

    valid = shift_labels.ne(-100).to(token_ce.dtype)
    if sample_weights is not None:
        weights = sample_weights.to(token_ce.device).to(token_ce.dtype).view(-1, 1)
        token_ce = token_ce * weights
        valid = valid * weights
    denom = valid.sum().clamp_min(1.0)
    ce = token_ce.sum() / denom

    if z_loss_coef and z_loss_coef > 0:
        # logsumexp over the vocab = log partition function; penalising its
        # square keeps logits from drifting and stabilises bf16 at higher LR.
        logz = torch.logsumexp(shift_logits, dim=-1)
        zterm = (logz * logz) * shift_labels.ne(-100).to(logz.dtype)
        zloss = zterm.sum() / denom
        loss = ce + z_loss_coef * zloss
    else:
        zloss = torch.zeros((), device=ce.device, dtype=ce.dtype)
        loss = ce

    return loss, ce.detach(), zloss.detach()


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

    if args.lr_scheduler == "wsd":
        # Warmup -> Stable (constant) -> Decay over the final lr_decay_frac.
        decay_frac = min(max(args.lr_decay_frac, 0.0), 1.0)
        decay_start = decay_steps * (1.0 - decay_frac)
        if step < decay_start:
            return 1.0
        span = max(decay_steps - decay_start, 1.0)
        progress = min(max((step - decay_start) / span, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return args.lr_min_ratio + (1.0 - args.lr_min_ratio) * cosine

    # Cosine (default fallback).
    if decay_steps <= warmup_steps:
        return args.lr_min_ratio
    progress = (step - warmup_steps) / (decay_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return args.lr_min_ratio + (1.0 - args.lr_min_ratio) * cosine


class LRSchedule:
    """Minimal multiplicative LR schedule that works for any optimizer.

    Scales every parameter group's base LR by ``lr_factor(step, args)`` — so a
    CombinedOptimizer (Muon + AdamW) keeps a fixed ratio between its groups while
    both follow the same warmup/decay curve. Unlike ``LambdaLR`` it does not
    require the optimizer to subclass ``torch.optim.Optimizer``.
    """

    def __init__(self, optimizer, args: argparse.Namespace, last_epoch: int = -1):
        self.optimizer = optimizer
        self.args = args
        self.base_lrs = []
        for group in optimizer.param_groups:
            base = group.get("initial_lr", group["lr"])
            group.setdefault("initial_lr", base)
            self.base_lrs.append(base)
        self.last_epoch = last_epoch
        self.step()

    def _apply(self) -> None:
        factor = lr_factor(self.last_epoch, self.args)
        for group, base in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base * factor

    def step(self) -> None:
        self.last_epoch += 1
        self._apply()

    def state_dict(self):
        return {"last_epoch": self.last_epoch, "base_lrs": self.base_lrs}

    def load_state_dict(self, state) -> None:
        self.last_epoch = int(state["last_epoch"])
        if state.get("base_lrs"):
            self.base_lrs = list(state["base_lrs"])
        self._apply()


def make_scheduler(optimizer, args: argparse.Namespace) -> "LRSchedule":
    return LRSchedule(optimizer, args)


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


def build_config(args: argparse.Namespace, tokenizer: StreamingCharTokenizer):
    """Build a modern decoder-only config, or reload one when resuming."""

    has_checkpoint_config = bool(
        args.resume_from and os.path.isfile(os.path.join(args.resume_from, "config.json"))
    )
    if has_checkpoint_config:
        config = AutoConfig.from_pretrained(args.resume_from)
        # Adopt the checkpoint's geometry so the reported knobs match reality.
        args.input_size = getattr(config, "max_position_embeddings", args.input_size)
        args.embed_size = config.hidden_size
        args.layer_num = config.num_hidden_layers
        args.head_num = config.num_attention_heads
        return config

    hidden = args.embed_size if args.embed_size is not None else DEFAULT_EMBED_SIZE
    layers = args.layer_num if args.layer_num is not None else DEFAULT_LAYER_NUM
    heads = args.head_num if args.head_num is not None else DEFAULT_HEAD_NUM
    kv_heads = args.kv_head_num if args.kv_head_num is not None else heads
    head_dim = hidden // heads
    if head_dim % 2 != 0:
        raise ValueError(
            "hidden ({}) / heads ({}) = head_dim {} must be even for RoPE".format(
                hidden, heads, head_dim
            )
        )
    intermediate = (
        args.intermediate_size
        if args.intermediate_size is not None
        else default_intermediate_size(hidden)
    )
    input_size = args.input_size if args.input_size is not None else DEFAULT_INPUT_SIZE

    common = dict(
        vocab_size=tokenizer.vocab_size,
        hidden_size=hidden,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        intermediate_size=intermediate,
        hidden_act="silu",
        max_position_embeddings=input_size,
        rope_theta=args.rope_theta,
        rms_norm_eps=1e-6,
        attention_dropout=args.dropout,
        tie_word_embeddings=args.tie_embeddings,
        initializer_range=0.02,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=False,
        attn_implementation=os.environ.get("ATTN_IMPLEMENTATION", "sdpa"),
    )

    if args.arch == "qwen3":
        # Qwen3 gives RoPE + RMSNorm + SwiGLU + per-head QK-norm out of the box.
        return Qwen3Config(**common)  # type: ignore[arg-type]
    if args.arch == "llama":
        # Llama: RoPE + RMSNorm + SwiGLU (no QK-norm).
        return LlamaConfig(**common)  # type: ignore[arg-type]
    raise ValueError("unknown --arch {}".format(args.arch))


def build_model(config, args: argparse.Namespace, device: torch.device) -> torch.nn.Module:
    if args.resume_from and os.path.isfile(os.path.join(args.resume_from, "config.json")):
        model = AutoModelForCausalLM.from_pretrained(args.resume_from, config=config)
    else:
        model = AutoModelForCausalLM.from_config(config)
    model = model.to(device)
    if args.gradient_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
    return model


def _classify_params(named: List[Tuple[str, torch.nn.Parameter]]):
    """Split parameters into (muon 2D hidden weights, adam-decay, adam-nodecay).

    Embeddings and the LM head are never sent to Muon (orthogonalisation is only
    meaningful for the transformer's square-ish weight matrices); norms and any
    biases (ndim < 2) never get weight decay.
    """

    muon, adam_decay, adam_nodecay = [], [], []
    for name, param in named:
        if not param.requires_grad:
            continue
        lowered = name.lower()
        is_embed = "embed_tokens" in lowered or "lm_head" in lowered
        if param.ndim >= 2 and not is_embed:
            muon.append(param)
        elif "embed_tokens" in lowered:
            adam_nodecay.append(param)  # token embeddings: no weight decay
        elif param.ndim >= 2:
            adam_decay.append(param)  # untied lm_head
        else:
            adam_nodecay.append(param)  # norms, biases
    return muon, adam_decay, adam_nodecay


def make_optimizer(model: torch.nn.Module, args: argparse.Namespace, device: torch.device):
    named = list(unwrap_model(model).named_parameters())
    fused = args.fused_adamw and device.type == "cuda"
    betas = (args.adam_beta1, args.adam_beta2)

    if args.optimizer == "muon":
        muon_params, adam_decay, adam_nodecay = _classify_params(named)
        adam = torch.optim.AdamW(
            [
                {"params": adam_decay, "weight_decay": args.weight_decay},
                {"params": adam_nodecay, "weight_decay": 0.0},
            ],
            lr=args.learning_rate,
            betas=betas,
            eps=args.adam_eps,
            fused=fused,
        )
        muon = Muon(
            muon_params,
            lr=args.muon_lr,
            momentum=args.muon_momentum,
            weight_decay=args.weight_decay,
        )
        # AdamW first so param_groups[0] is the reported (embedding/head) LR.
        return CombinedOptimizer([adam, muon])

    # Plain AdamW: classic decay / no-decay split over every parameter.
    decay, no_decay = [], []
    for name, param in named:
        if not param.requires_grad:
            continue
        lowered = name.lower()
        if param.ndim < 2 or "norm" in lowered or name.endswith(".bias") or "embed_tokens" in lowered:
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": args.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=args.learning_rate,
        betas=betas,
        eps=args.adam_eps,
        fused=fused,
    )


def set_scheduler_position(optimizer, scheduler, args: argparse.Namespace, step: int) -> None:
    scheduler.last_epoch = step
    factor = lr_factor(step, args)
    for group, base_lr in zip(optimizer.param_groups, scheduler.base_lrs):
        group["lr"] = base_lr * factor
