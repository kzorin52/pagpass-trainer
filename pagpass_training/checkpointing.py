import argparse
import json
import os
import random
import shutil
from typing import Dict, Optional

import torch

from .modeling import unwrap_model


def _same_float(left, right) -> bool:
    if left is None or right is None:
        return left is right
    return abs(float(left) - float(right)) <= 1e-12


def _metric_contract_changed(args: argparse.Namespace, loaded_args: Dict[str, object]) -> bool:
    if not loaded_args:
        return False

    float_fields = ["validation_rate", "eval_label_smoothing"]
    int_fields = ["eval_batches", "input_size"]
    for field in float_fields:
        if field in loaded_args and not _same_float(getattr(args, field), loaded_args.get(field)):
            return True
    for field in int_fields:
        if field in loaded_args and int(getattr(args, field)) != int(loaded_args[field]):
            return True
    return False


def save_training_state(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    output_dir: str,
    step: int,
    best_eval_loss: Optional[float],
    bad_eval_count: int,
    args: argparse.Namespace,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    unwrap_model(model).save_pretrained(output_dir)
    state = {
        "global_step": step,
        "best_eval_loss": best_eval_loss,
        "bad_eval_count": bad_eval_count,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler.is_enabled() else None,
        "random_state": random.getstate(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "args": vars(args),
    }
    torch.save(state, os.path.join(output_dir, "training_state.pt"))
    with open(os.path.join(output_dir, "training_state.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "global_step": step,
                "best_eval_loss": best_eval_loss,
                "bad_eval_count": bad_eval_count,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "lr_scheduler": args.lr_scheduler,
                "warmup_steps": args.warmup_steps,
                "lr_decay_steps": args.lr_decay_steps,
                "lr_min_ratio": args.lr_min_ratio,
                "batch_size": args.batch_size,
                "grad_accum_steps": args.grad_accum_steps,
                "effective_batch_size": args.batch_size * args.grad_accum_steps,
                "precision": args.precision,
                "num_workers": args.num_workers,
                "shuffle_buffer": args.shuffle_buffer,
                "validation_rate": args.validation_rate,
                "eval_batches": args.eval_batches,
                "auto_tune": args.auto_tune,
                "auto_profile": args.auto_profile,
            },
            handle,
            indent=2,
        )


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    output_dir: str,
    step: int,
    keep_last: int,
    best_eval_loss: Optional[float],
    bad_eval_count: int,
    args: argparse.Namespace,
) -> None:
    checkpoint_dir = os.path.join(output_dir, "checkpoints", "step-{}".format(step))
    save_training_state(
        model,
        optimizer,
        scheduler,
        scaler,
        checkpoint_dir,
        step,
        best_eval_loss,
        bad_eval_count,
        args,
    )

    checkpoints_root = os.path.join(output_dir, "checkpoints")
    checkpoints = [
        os.path.join(checkpoints_root, name)
        for name in os.listdir(checkpoints_root)
        if name.startswith("step-")
    ]
    checkpoints.sort(key=lambda path: int(os.path.basename(path).split("-")[1]))
    while len(checkpoints) > keep_last:
        old = checkpoints.pop(0)
        shutil.rmtree(old)


def torch_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def move_optimizer_state(
    optimizer,
    device: torch.device,
) -> None:
    # CombinedOptimizer exposes a *merged copy* of state; mutate the real
    # sub-optimizer state dicts instead so the move actually persists.
    sub_optimizers = getattr(optimizer, "optimizers", None) or [optimizer]
    for opt in sub_optimizers:
        for state in opt.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device)


def infer_latest_logged_step(log_dir: str) -> int:
    if not os.path.isdir(log_dir):
        return 0
    logs = [
        os.path.join(log_dir, filename)
        for filename in os.listdir(log_dir)
        if filename.startswith("streaming-") and filename.endswith(".log")
    ]
    if not logs:
        return 0
    latest = max(logs, key=os.path.getmtime)
    step = 0
    with open(latest, "r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            marker = "step="
            if marker not in line:
                continue
            after = line.split(marker, 1)[1]
            value = after.split(" ", 1)[0]
            if value.isdigit():
                step = max(step, int(value))
    return step


def load_training_state(
    resume_from: Optional[str],
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, object]:
    state = {
        "global_step": args.initial_step,
        "best_eval_loss": None,
        "bad_eval_count": 0,
        "loaded_training_state": False,
        "reset_best_reason": None,
    }
    if not resume_from:
        return state

    state_path = os.path.join(resume_from, "training_state.pt")
    if not os.path.isfile(state_path):
        if args.initial_step == 0:
            state["global_step"] = infer_latest_logged_step(args.log_path)
        return state

    loaded = torch_load(state_path)
    optimizer.load_state_dict(loaded["optimizer"])
    move_optimizer_state(optimizer, device)
    scheduler.load_state_dict(loaded["scheduler"])
    if scaler.is_enabled() and loaded.get("scaler") is not None:
        scaler.load_state_dict(loaded["scaler"])

    random_state = loaded.get("random_state")
    if random_state is not None:
        random.setstate(random_state)
    torch_rng_state = loaded.get("torch_rng_state")
    if torch_rng_state is not None:
        torch.set_rng_state(torch_rng_state.cpu())
    cuda_rng_state_all = loaded.get("cuda_rng_state_all")
    if torch.cuda.is_available() and cuda_rng_state_all is not None:
        torch.cuda.set_rng_state_all([state.cpu() for state in cuda_rng_state_all])

    state["global_step"] = int(loaded.get("global_step", 0))
    loaded_args = loaded.get("args", {})
    reset_best_reason = None
    if args.reset_best_on_resume:
        reset_best_reason = "requested"
    elif _metric_contract_changed(args, loaded_args):
        reset_best_reason = "validation settings changed"

    if reset_best_reason:
        state["best_eval_loss"] = None
        state["bad_eval_count"] = 0
        state["reset_best_reason"] = reset_best_reason
    else:
        state["best_eval_loss"] = loaded.get("best_eval_loss")
        state["bad_eval_count"] = int(loaded.get("bad_eval_count", 0))
    state["loaded_training_state"] = True
    return state
