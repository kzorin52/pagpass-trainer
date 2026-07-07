import argparse
import os
import random
import time
from contextlib import nullcontext
from typing import Optional

import torch
from transformers import GPT2LMHeadModel

from .autotune import apply_auto_tuning, format_hardware, format_tuned_args
from .checkpointing import load_training_state, save_checkpoint, save_training_state
from .data import load_pattern_weights, make_loader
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
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def evaluate(
    model: GPT2LMHeadModel,
    dataset_path: str,
    tokenizer: StreamingCharTokenizer,
    args: argparse.Namespace,
    device: torch.device,
) -> Optional[float]:
    if args.validation_rate <= 0 or args.eval_batches <= 0:
        return None

    model.eval()
    loader = make_loader(dataset_path, tokenizer, args, split="eval")
    total_loss = 0.0
    total_batches = 0

    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            )
            loss = causal_lm_loss(outputs.logits, batch["labels"], args.eval_label_smoothing)
            total_loss += float(loss.detach().cpu())
            total_batches += 1
            if total_batches >= args.eval_batches:
                break

    model.train()
    if total_batches == 0:
        return None
    return total_loss / total_batches


def train(args: argparse.Namespace) -> None:
    random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hardware = apply_auto_tuning(args, device)
    tokenizer = StreamingCharTokenizer(args.vocabfile_path)
    pattern_weights = load_pattern_weights(args)

    config = build_config(args, tokenizer)
    args.input_size = config.n_positions
    args.embed_size = config.n_embd
    args.layer_num = config.n_layer
    args.head_num = config.n_head

    print("Auto tune: {} ({})".format(args.auto_tune, args.auto_profile))
    print("Hardware: {}".format(format_hardware(hardware)))
    print("Tuned training settings:\n{}".format(format_tuned_args(args)))

    if args.dry_run:
        return

    if args.resume_from:
        model = GPT2LMHeadModel.from_pretrained(args.resume_from, config=config).to(device)
    else:
        model = GPT2LMHeadModel(config).to(device)
    model.loss_type = "ForCausalLM"
    if args.gradient_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
    if args.compile_model:
        model = torch.compile(model, mode=args.compile_mode)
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

    print("Device: {}".format(device))
    print("Precision: {}".format(args.precision if use_amp else "fp32"))
    print("Gradient checkpointing: {}".format(args.gradient_checkpointing))
    print("Compile model: {}".format(args.compile_model))
    print("Num parameters: {}".format(unwrap_model(model).num_parameters()))
    print("Input size: {}".format(args.input_size))
    print("Dataset: {}".format(args.dataset_path))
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

    os.makedirs(args.model_path, exist_ok=True)
    os.makedirs(args.log_path, exist_ok=True)
    log_file = os.path.join(args.log_path, time.strftime("streaming-%Y%m%d-%H%M%S.log"))

    global_step = int(resume_state["global_step"])
    best_eval_loss = resume_state["best_eval_loss"]
    bad_eval_count = int(resume_state["bad_eval_count"])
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
        )
        optimizer.zero_grad(set_to_none=True)
        for micro_step, batch in enumerate(train_loader, start=1):
            batch = move_batch(batch, device)

            autocast_context = (
                torch.autocast(device_type=device.type, dtype=amp_dtype)
                if use_amp
                else nullcontext()
            )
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

            if micro_step % args.grad_accum_steps != 0:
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
                message = "epoch={} step={} loss={:.6f} lr={:.8f}".format(
                    epoch + 1,
                    global_step,
                    float(loss.detach().cpu()) * args.grad_accum_steps,
                    optimizer.param_groups[0]["lr"],
                )
                print(message, flush=True)
                with open(log_file, "a", encoding="utf-8") as handle:
                    handle.write(message + "\n")

            if args.eval_step > 0 and global_step % args.eval_step == 0:
                if args.save_last_on_eval:
                    save_training_state(
                        model,
                        optimizer,
                        scheduler,
                        scaler,
                        os.path.join(args.model_path, "last-step"),
                        global_step,
                        best_eval_loss,
                        bad_eval_count,
                        args,
                    )
                eval_loss = evaluate(model, args.dataset_path, tokenizer, args, device)
                if eval_loss is not None:
                    message = "epoch={} step={} eval_loss={:.6f}".format(
                        epoch + 1,
                        global_step,
                        eval_loss,
                    )
                    print(message, flush=True)
                    with open(log_file, "a", encoding="utf-8") as handle:
                        handle.write(message + "\n")

                    if best_eval_loss is None or eval_loss < best_eval_loss:
                        best_eval_loss = eval_loss
                        bad_eval_count = 0
                        save_training_state(
                            model,
                            optimizer,
                            scheduler,
                            scaler,
                            os.path.join(args.model_path, "best-step"),
                            global_step,
                            best_eval_loss,
                            bad_eval_count,
                            args,
                        )
                    else:
                        bad_eval_count += 1
                        if args.early_stop > 0 and bad_eval_count >= args.early_stop:
                            stop_training = True
                            break

            if args.save_step > 0 and global_step % args.save_step == 0:
                save_checkpoint(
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
                )

            if args.max_steps > 0 and global_step >= args.max_steps:
                stop_training = True
                break

    last_dir = os.path.join(args.model_path, "last-step")
    save_training_state(
        model,
        optimizer,
        scheduler,
        scaler,
        last_dir,
        global_step,
        best_eval_loss,
        bad_eval_count,
        args,
    )
    print("Model saved in {}".format(last_dir))
