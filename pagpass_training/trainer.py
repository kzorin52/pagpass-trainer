import argparse
import json
import os
import random
import time
from contextlib import nullcontext
from typing import Any, Optional

import torch
from torch.nn.parallel import DistributedDataParallel
from transformers import GPT2LMHeadModel

from .autotune import apply_auto_tuning, format_hardware, format_tuned_args
from .checkpointing import load_training_state, save_checkpoint, save_training_state
from .data import is_packed_dataset, load_pattern_weights, make_loader
from .distributed import (
    DistInfo,
    all_ranks_alive,
    barrier,
    cleanup_distributed,
    reduce_loss_count,
    setup_distributed,
)
from .modeling import (
    build_config,
    causal_lm_loss,
    make_optimizer,
    make_scheduler,
    move_batch,
    set_scheduler_position,
    unwrap_model,
)
from .tokenizer import StreamingCharTokenizer


def make_grad_scaler(enabled: bool):
    return torch.amp.GradScaler("cuda", enabled=enabled)


def _packed_meta_path(dataset_path: str) -> str:
    if dataset_path.endswith(".train.bin"):
        return dataset_path[: -len(".train.bin")] + ".meta.json"
    return dataset_path[:-4] + ".meta.json"


def _maybe_apply_packed_meta(args: argparse.Namespace) -> Optional[dict]:
    """When training from a packed .bin, adopt the width baked into its meta."""

    if not is_packed_dataset(args.dataset_path):
        return None
    meta_path = _packed_meta_path(args.dataset_path)
    if not os.path.isfile(meta_path):
        return None
    with open(meta_path, "r", encoding="utf-8") as handle:
        meta = json.load(handle)
    if args.input_size is None and meta.get("input_size"):
        args.input_size = int(meta["input_size"])
    return meta


def evaluate(
    model: Any,
    dataset_path: str,
    tokenizer: StreamingCharTokenizer,
    args: argparse.Namespace,
    device: torch.device,
    dist_info: DistInfo,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> Optional[float]:
    if args.validation_rate <= 0 or args.eval_batches <= 0:
        return None

    loader = make_loader(
        dataset_path,
        tokenizer,
        args,
        split="eval",
        rank=dist_info.rank,
        world_size=dist_info.world_size,
    )
    if loader is None:
        return None

    model.eval()
    # Accumulate on-device and sync once at the end instead of blocking on a
    # host copy every eval batch.
    loss_acc = torch.zeros((), device=device, dtype=torch.float64)
    total_batches = 0
    autocast_context = (
        torch.autocast(device_type=device.type, dtype=amp_dtype) if use_amp else nullcontext()
    )

    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)
            with autocast_context:
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                )
                loss = causal_lm_loss(
                    outputs.logits, batch["labels"], args.eval_label_smoothing
                )
            loss_acc += loss.detach().double()
            total_batches += 1
            if total_batches >= args.eval_batches:
                break

    model.train()
    loss_sum = float(loss_acc)
    # Reduce unconditionally so every rank agrees on the count (and thus on the
    # None result) even if some rank's eval shard was empty.
    loss_sum, count = reduce_loss_count(loss_sum, float(total_batches), dist_info)
    if count == 0:
        return None
    return loss_sum / count


def _log(message: str, log_file: str, dist_info: DistInfo) -> None:
    if not dist_info.is_main:
        return
    print(message, flush=True)
    with open(log_file, "a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def _save_on_main(dist_info: DistInfo, save_fn) -> None:
    if dist_info.is_main:
        save_fn()
    barrier(dist_info)


def train(args: argparse.Namespace) -> None:
    dist_info = setup_distributed()
    try:
        _train(args, dist_info)
    finally:
        cleanup_distributed(dist_info)


def _train(args: argparse.Namespace, dist_info: DistInfo) -> None:
    random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # Fixed batch shapes -> let cuDNN pick fast algorithms and enable TF32 for
    # the fp32 matmuls in the loss upcast path.
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    device = dist_info.device
    _maybe_apply_packed_meta(args)
    hardware = apply_auto_tuning(args, device, world_size=dist_info.world_size)
    tokenizer = StreamingCharTokenizer(args.vocabfile_path)
    pattern_weights = load_pattern_weights(args)
    if pattern_weights and is_packed_dataset(args.dataset_path):
        if dist_info.is_main:
            print("Pattern weighting is not supported on the packed .bin path; ignoring.")
        pattern_weights = {}

    config = build_config(args, tokenizer)
    args.input_size = config.n_positions
    args.embed_size = config.n_embd
    args.layer_num = config.n_layer
    args.head_num = config.n_head

    if dist_info.is_main:
        print("Auto tune: {} ({})".format(args.auto_tune, args.auto_profile))
        print("World size: {} (backend: {})".format(dist_info.world_size, dist_info.backend))
        print("Hardware: {}".format(format_hardware(hardware)))
        print("Tuned training settings:\n{}".format(format_tuned_args(args, dist_info.world_size)))

    if args.dry_run:
        return

    if args.resume_from:
        base_model = GPT2LMHeadModel.from_pretrained(args.resume_from, config=config).to(device)
    else:
        base_model = GPT2LMHeadModel(config).to(device)
    base_model.loss_type = "ForCausalLM"
    if args.gradient_checkpointing:
        base_model.config.use_cache = False
        base_model.gradient_checkpointing_enable()

    # Compile the inner module first, then wrap with DDP. This keeps DDP's
    # no_sync() context (used for gradient accumulation) directly available on
    # the returned object and avoids re-tracing per rank. `model` legitimately
    # changes type here (GPT2 -> OptimizedModule -> DDP), so it is typed Any.
    model: Any = base_model
    if args.compile_model:
        model = torch.compile(model, mode=args.compile_mode)
    if dist_info.is_distributed:
        ddp_kwargs = {}
        if device.type == "cuda":
            ddp_kwargs["device_ids"] = [dist_info.local_rank]
            ddp_kwargs["output_device"] = dist_info.local_rank
        model = DistributedDataParallel(model, **ddp_kwargs)

    optimizer = make_optimizer(model, args, device)
    scheduler = make_scheduler(optimizer, args)

    use_amp = device.type == "cuda" and args.precision != "fp32"
    amp_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
    scaler = make_grad_scaler(use_amp and args.precision == "fp16")
    resume_state = load_training_state(
        args.resume_from,
        optimizer,
        scheduler,
        scaler,
        args,
        device,
    )
    if args.resume_from and not resume_state["loaded_training_state"]:
        set_scheduler_position(
            optimizer,
            scheduler,
            args,
            int(resume_state["global_step"]),
        )

    if dist_info.is_main:
        print("Device: {}".format(device))
        print("Precision: {}".format(args.precision if use_amp else "fp32"))
        print("Gradient checkpointing: {}".format(args.gradient_checkpointing))
        print("Compile model: {}".format(args.compile_model))
        print("Distributed (DDP): {}".format(dist_info.is_distributed))
        print("Num parameters: {}".format(unwrap_model(model).num_parameters()))
        print("Input size: {}".format(args.input_size))
        print("Dataset: {} (packed: {})".format(args.dataset_path, is_packed_dataset(args.dataset_path)))
        if args.resume_from:
            print("Resumed model weights from: {}".format(args.resume_from))
            print("Resumed training state: {}".format(resume_state["loaded_training_state"]))
            if resume_state.get("reset_best_reason"):
                print("Reset best eval tracking: {}".format(resume_state["reset_best_reason"]))
        print("LR scheduler: {}".format(args.lr_scheduler))
        print("Learning rate: {:.8f}".format(optimizer.param_groups[0]["lr"]))
        print("Fused AdamW: {}".format(args.fused_adamw and device.type == "cuda"))
        print("Max grad norm: {}".format(args.max_grad_norm))
        print("Label smoothing: {}".format(args.label_smoothing))
        print("Eval label smoothing: {}".format(args.eval_label_smoothing))
        print("Pattern weights: {}".format(len(pattern_weights)))
        print("Validation rate: {}".format(args.validation_rate))

    if dist_info.is_main:
        os.makedirs(args.model_path, exist_ok=True)
        os.makedirs(args.log_path, exist_ok=True)
    barrier(dist_info)
    log_file = os.path.join(args.log_path, time.strftime("streaming-%Y%m%d-%H%M%S.log"))

    global_step = int(resume_state["global_step"])  # type: ignore[call-overload]
    _best = resume_state["best_eval_loss"]
    best_eval_loss: Optional[float] = float(_best) if _best is not None else None
    bad_eval_count = int(resume_state["bad_eval_count"])  # type: ignore[call-overload]
    stop_training = False
    model.train()

    for epoch in range(args.epoch_num):
        if stop_training:
            break

        train_loader = make_loader(
            args.dataset_path,
            tokenizer,
            args,
            split="train",
            pattern_weights=pattern_weights,
            rank=dist_info.rank,
            world_size=dist_info.world_size,
            epoch=epoch,
        )
        assert train_loader is not None  # only the eval split can be None
        optimizer.zero_grad(set_to_none=True)
        train_iter = iter(train_loader)
        micro_step = 0

        while True:
            # Fetch in lockstep so all ranks end the epoch together.
            try:
                batch = next(train_iter)
                alive = 1
            except StopIteration:
                batch = None
                alive = 0
            if not all_ranks_alive(alive, dist_info):
                break
            assert batch is not None  # guaranteed once every rank is still alive

            micro_step += 1
            batch = move_batch(batch, device)
            is_accum_step = micro_step % args.grad_accum_steps != 0

            # Skip the gradient all-reduce on accumulation micro-steps.
            sync_context = (
                model.no_sync()
                if (dist_info.is_distributed and is_accum_step)
                else nullcontext()
            )
            autocast_context = (
                torch.autocast(device_type=device.type, dtype=amp_dtype)
                if use_amp
                else nullcontext()
            )
            with sync_context:
                with autocast_context:
                    outputs = model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                    )
                    loss = (
                        causal_lm_loss(
                            outputs.logits,
                            batch["labels"],
                            args.label_smoothing,
                            batch.get("sample_weights"),
                        )
                        / args.grad_accum_steps
                    )

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

            if is_accum_step:
                continue

            if scaler.is_enabled():
                if args.max_grad_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                if args.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if global_step % 50 == 0:
                _log(
                    "epoch={} step={} loss={:.6f} lr={:.8f}".format(
                        epoch + 1,
                        global_step,
                        float(loss.detach()) * args.grad_accum_steps,
                        optimizer.param_groups[0]["lr"],
                    ),
                    log_file,
                    dist_info,
                )

            if args.eval_step > 0 and global_step % args.eval_step == 0:
                if args.save_last_on_eval:
                    _save_on_main(
                        dist_info,
                        lambda: save_training_state(
                            model,
                            optimizer,
                            scheduler,
                            scaler,
                            os.path.join(args.model_path, "last-step"),
                            global_step,
                            best_eval_loss,
                            bad_eval_count,
                            args,
                        ),
                    )
                eval_loss = evaluate(
                    model, args.dataset_path, tokenizer, args, device, dist_info, amp_dtype, use_amp
                )
                if eval_loss is not None:
                    _log(
                        "epoch={} step={} eval_loss={:.6f}".format(epoch + 1, global_step, eval_loss),
                        log_file,
                        dist_info,
                    )

                    if best_eval_loss is None or eval_loss < best_eval_loss:
                        best_eval_loss = eval_loss
                        bad_eval_count = 0
                        _save_on_main(
                            dist_info,
                            lambda: save_training_state(
                                model,
                                optimizer,
                                scheduler,
                                scaler,
                                os.path.join(args.model_path, "best-step"),
                                global_step,
                                best_eval_loss,
                                bad_eval_count,
                                args,
                            ),
                        )
                    else:
                        bad_eval_count += 1
                        if args.early_stop > 0 and bad_eval_count >= args.early_stop:
                            stop_training = True
                            break

            if args.save_step > 0 and global_step % args.save_step == 0:
                _save_on_main(
                    dist_info,
                    lambda: save_checkpoint(
                        model,
                        optimizer,
                        scheduler,
                        scaler,
                        args.model_path,
                        global_step,
                        args.save_total_limit,
                        best_eval_loss,
                        bad_eval_count,
                        args,
                    ),
                )

            if args.max_steps > 0 and global_step >= args.max_steps:
                stop_training = True
                break

    last_dir = os.path.join(args.model_path, "last-step")
    _save_on_main(
        dist_info,
        lambda: save_training_state(
            model,
            optimizer,
            scheduler,
            scaler,
            last_dir,
            global_step,
            best_eval_loss,
            bad_eval_count,
            args,
        ),
    )
    if dist_info.is_main:
        print("Model saved in {}".format(last_dir))
