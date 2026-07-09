import argparse
import json
import os
import random
import time
from contextlib import nullcontext
from typing import Any, Optional

import torch
from torch.nn.parallel import DistributedDataParallel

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
    build_model,
    lm_loss,
    make_optimizer,
    make_scheduler,
    move_batch,
    set_scheduler_position,
    unwrap_model,
)
from .progress import eta_seconds, fmt_count, fmt_duration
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
                _, ce, _ = lm_loss(
                    outputs.logits,
                    batch["labels"],
                    label_smoothing=args.eval_label_smoothing,
                    logit_softcap=args.logit_softcap,
                )
            loss_acc += ce.double()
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
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()  # quiet the per-save "Writing model shards" bars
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
    # Sync the reported knobs to whatever the (possibly reloaded) config actually is.
    args.input_size = config.max_position_embeddings
    args.embed_size = config.hidden_size
    args.layer_num = config.num_hidden_layers
    args.head_num = config.num_attention_heads
    args.kv_head_num = config.num_key_value_heads
    args.intermediate_size = config.intermediate_size

    if dist_info.is_main:
        print("Auto tune: {} ({})".format(args.auto_tune, args.auto_profile))
        print("World size: {} (backend: {})".format(dist_info.world_size, dist_info.backend))
        print("Hardware: {}".format(format_hardware(hardware)))
        print("Tuned training settings:\n{}".format(format_tuned_args(args, dist_info.world_size)))

    if args.dry_run:
        return

    # Muon does the Newton-Schulz step in fp32/bf16 and is validated without the
    # fp16 GradScaler; fall back to bf16 (all target GPUs support it) if asked.
    if args.optimizer == "muon" and args.precision == "fp16":
        if dist_info.is_main:
            print("Muon optimizer requires bf16/fp32; switching precision fp16 -> bf16.")
        args.precision = "bf16"

    base_model = build_model(config, args, device)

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
        n_params = unwrap_model(model).num_parameters()
        # Non-embedding params drive the 6*N*tokens training-FLOP estimate.
        n_embed = sum(
            p.numel()
            for name, p in unwrap_model(model).named_parameters()
            if "embed_tokens" in name.lower() or "lm_head" in name.lower()
        )
        n_flops_params = max(1, n_params - n_embed)
        eff_batch = args.batch_size * args.grad_accum_steps * max(1, dist_info.world_size)
        print("Architecture: {}".format(args.arch))
        print("Num parameters: {} (non-embedding: {})".format(n_params, n_flops_params))
        print("Est. train FLOPs/token: {:.3e} (6*N_non_embed)".format(6.0 * n_flops_params))
        print("Est. FLOPs/optimizer-step: {:.3e}".format(6.0 * n_flops_params * eff_batch * args.input_size))
        print("Input size: {}".format(args.input_size))
        print("Dataset: {} (packed: {})".format(args.dataset_path, is_packed_dataset(args.dataset_path)))
        if args.resume_from:
            print("Resumed model weights from: {}".format(args.resume_from))
            print("Resumed training state: {}".format(resume_state["loaded_training_state"]))
            if resume_state.get("reset_best_reason"):
                print("Reset best eval tracking: {}".format(resume_state["reset_best_reason"]))
        print("Optimizer: {}".format(args.optimizer))
        print("LR scheduler: {}".format(args.lr_scheduler))
        print("Learning rate (adamw group): {:.8f}".format(optimizer.param_groups[0]["lr"]))
        if args.optimizer == "muon":
            print("Muon LR: {} (momentum {})".format(args.muon_lr, args.muon_momentum))
        print("Fused AdamW: {}".format(args.fused_adamw and device.type == "cuda"))
        print("Max grad norm: {}".format(args.max_grad_norm))
        print("Label smoothing: {}".format(args.label_smoothing))
        print("z-loss coef: {}".format(args.z_loss_coef))
        print("Logit softcap: {}".format(args.logit_softcap))
        print("Eval label smoothing: {}".format(args.eval_label_smoothing))
        print("Pattern weights: {}".format(len(pattern_weights)))
        print("Validation rate: {}".format(args.validation_rate))

    if dist_info.is_main:
        os.makedirs(args.model_path, exist_ok=True)
        os.makedirs(args.log_path, exist_ok=True)
    barrier(dist_info)
    log_file = os.path.join(args.log_path, time.strftime("streaming-%Y%m%d-%H%M%S.log"))

    # Optional task-native metric: load the held-out password set once, on the
    # main rank only (generation is auxiliary and runs on rank 0).
    guess_test = None
    if args.eval_guessing and dist_info.is_main:
        from .data import _packed_eval_path
        from .evaluate_guessing import load_test_passwords

        if is_packed_dataset(args.dataset_path):
            val_bin = _packed_eval_path(args.dataset_path)
            if os.path.isfile(val_bin):
                guess_test = load_test_passwords(
                    val_bin, tokenizer, args.input_size, max_rows=1_000_000
                )
                print("Guess-coverage test set: {} unique passwords".format(len(guess_test)))
            else:
                print("eval_guessing: no {} found; disabling.".format(val_bin))
        else:
            print("eval_guessing requires a packed .bin dataset; disabling.")

    global_step = int(resume_state["global_step"])  # type: ignore[call-overload]
    _best = resume_state["best_eval_loss"]
    best_eval_loss: Optional[float] = float(_best) if _best is not None else None
    bad_eval_count = int(resume_state["bad_eval_count"])  # type: ignore[call-overload]
    stop_training = False
    t_log = time.time()
    tokens_since_log = 0
    # ETA anchors: wall clock and step at the start of *this* run (post-resume),
    # and the step count we're heading for (max_steps, else the decay horizon).
    t_start = time.time()
    start_step = global_step
    target_steps = args.max_steps if args.max_steps and args.max_steps > 0 else (
        args.lr_decay_steps if args.lr_decay_steps and args.lr_decay_steps > 0 else 0)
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
                    loss, ce, zloss = lm_loss(
                        outputs.logits,
                        batch["labels"],
                        label_smoothing=args.label_smoothing,
                        sample_weights=batch.get("sample_weights"),
                        z_loss_coef=args.z_loss_coef,
                        logit_softcap=args.logit_softcap,
                    )
                    loss = loss / args.grad_accum_steps

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

            # Keep the latest metric tensors; convert to Python floats only when
            # we actually log, so we don't force a device sync every micro-step.
            last_ce, last_zloss = ce, zloss
            tokens_since_log += args.batch_size * args.input_size

            if is_accum_step:
                continue

            grad_norm = torch.zeros((), device=device)
            if scaler.is_enabled():
                if args.max_grad_norm > 0:
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                if args.max_grad_norm > 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if global_step % 50 == 0:
                now = time.time()
                elapsed = max(now - t_log, 1e-6)
                tokens_per_sec = tokens_since_log * max(1, dist_info.world_size) / elapsed
                t_log = now
                tokens_since_log = 0
                # Progress + ETA against the target step count (blank when open-ended).
                if target_steps > 0:
                    pct = 100.0 * global_step / target_steps
                    eta = eta_seconds(now - t_start, global_step - start_step,
                                      target_steps - start_step)
                    progress = "step {:,}/{:,} {:4.1f}% · ".format(global_step, target_steps, pct)
                    tail = " · {} elapsed · ETA {}".format(
                        fmt_duration(now - t_start),
                        fmt_duration(eta) if eta is not None else "--")
                else:
                    progress = "step {:,} · ".format(global_step)
                    tail = " · {} elapsed".format(fmt_duration(now - t_start))
                _log(
                    "{}ep {} · loss {:.4f} (ce {:.4f}, z {:.2e}) · lr {:.2e} · "
                    "gnorm {:.2f} · {} tok/s{}".format(
                        progress,
                        epoch + 1,
                        float(loss.detach()) * args.grad_accum_steps,
                        float(last_ce),
                        float(last_zloss),
                        optimizer.param_groups[0]["lr"],
                        float(grad_norm),
                        fmt_count(tokens_per_sec),
                        tail,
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
                    is_best = best_eval_loss is None or eval_loss < best_eval_loss
                    _log(
                        "  eval @ step {:,} · eval_loss {:.4f} · best {:.4f}{}".format(
                            global_step, eval_loss,
                            eval_loss if is_best else best_eval_loss,
                            "  ← new best" if is_best else ""),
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

                # Task-native metric (independent of the CE-based best tracking).
                if args.eval_guessing and guess_test:
                    from .evaluate_guessing import guess_coverage

                    cov = guess_coverage(
                        model,
                        tokenizer,
                        device,
                        guess_test,
                        num_samples=args.guess_samples,
                        batch_size=args.guess_batch_size,
                        input_size=args.input_size,
                        temperature=args.guess_temperature,
                        amp_dtype=amp_dtype if use_amp else None,
                    )
                    _log(
                        "epoch={} step={} guess_cov={:.4%} unique={:.0f} valid={:.3f}".format(
                            epoch + 1, global_step, cov["coverage"], cov["unique"], cov["valid"]
                        ),
                        log_file,
                        dist_info,
                    )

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
