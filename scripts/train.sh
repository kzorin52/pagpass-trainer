#!/usr/bin/env bash
set -euo pipefail

# ---------------------------------------------------------------------------
# Multi-GPU aware training launcher.
#
# Detects the number of visible GPUs and, when there is more than one, launches
# the trainer under torchrun so every GPU runs its own DDP rank. With a single
# GPU (or CPU) it runs the trainer directly. All of the KNOB=value overrides
# below are forwarded as CLI flags exactly as before.
#
# Useful overrides:
#   NPROC=4                 force this many ranks (default: visible GPU count)
#   DATASET_PATH=...        text ready file OR a packed *.train.bin
#   AUTO_PROFILE=throughput|quality|balanced
#   COMPILE_MODEL=0         disable torch.compile (on by default on CUDA)
#   NNODES / NODE_RANK / MASTER_ADDR / MASTER_PORT   multi-node torchrun
# ---------------------------------------------------------------------------

root_dir="$(cd "$(dirname "$0")/.." && pwd)"
train_script="$root_dir/train_streaming.py"

dataset_name="${DATASET_NAME:-hashmob}"
dataset_path="${DATASET_PATH:-./dataset/${dataset_name}-cleaned-Train-ready.txt}"
model_path="${MODEL_PATH:-./model}"
log_path="${LOG_PATH:-./log}"
vocab_path="${VOCABFILE_PATH:-./tokenizer/vocab.json}"

if [ -n "${ULIMIT_NOFILE:-}" ]; then
  ulimit -n "$ULIMIT_NOFILE" 2>/dev/null || true
else
  hard_nofile="$(ulimit -Hn 2>/dev/null || printf '8192')"
  ulimit -n "$hard_nofile" 2>/dev/null || true
fi

# Resolve a Python interpreter that can import pagpass_training.
if [ -x "${VENV_PATH:-.venv}/bin/python" ]; then
  py="${VENV_PATH:-.venv}/bin/python"
elif [ -n "${PYTHON_BIN:-}" ]; then
  py="${PYTHON_BIN}"
elif command -v python3 >/dev/null 2>&1; then
  py="python3"
else
  py="python"
fi

# Count the GPUs this run may use.
count_gpus() {
  if [ -n "${NPROC:-}" ]; then
    printf '%s' "$NPROC"
    return
  fi
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    printf '%s' "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c '[0-9]'
    return
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    local n
    n="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || printf '0')"
    printf '%s' "$n"
    return
  fi
  printf '0'
}

ngpu="$(count_gpus)"
case "$ngpu" in
  ''|*[!0-9]*) ngpu=1 ;;
esac
[ "$ngpu" -ge 1 ] || ngpu=1

# Split host cores across ranks so the DataLoader pools do not oversubscribe.
cores="$(nproc 2>/dev/null || printf '8')"
omp=$(( cores / ngpu ))
[ "$omp" -ge 1 ] || omp=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$omp}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
# Fail fast instead of hanging if one rank dies mid-collective.
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_ASYNC_ERROR_HANDLING="${NCCL_ASYNC_ERROR_HANDLING:-1}"

extra_args=()

add_env_arg() {
  local name="$1"
  local flag="$2"
  if [ -n "${!name+x}" ]; then
    extra_args+=("$flag" "${!name}")
  fi
}

add_enabled_flag() {
  local name="$1"
  local flag="$2"
  if [ "${!name:-0}" = "1" ]; then
    extra_args+=("$flag")
  fi
}

if [ "${AUTO_TUNE:-1}" = "0" ]; then
  extra_args+=(--no_auto_tune)
fi
add_env_arg AUTO_PROFILE --auto_profile
add_enabled_flag DRY_RUN --dry_run
add_enabled_flag RESET_BEST_ON_RESUME --reset_best_on_resume

if [ -n "${RESUME_FROM:-}" ]; then
  extra_args+=(--resume_from "$RESUME_FROM" --initial_step "${INITIAL_STEP:-0}")
fi

add_env_arg RANDOM_SEED --random_seed
# Architecture (modern decoder-only: qwen3 default, or llama).
add_env_arg ARCH --arch
add_env_arg INPUT_SIZE --input_size
add_env_arg EMBED_SIZE --embed_size
add_env_arg LAYER_NUM --layer_num
add_env_arg HEAD_NUM --head_num
add_env_arg KV_HEAD_NUM --kv_head_num
add_env_arg INTERMEDIATE_SIZE --intermediate_size
add_env_arg ROPE_THETA --rope_theta
add_env_arg DROPOUT --dropout
add_env_arg BATCH_SIZE --batch_size
add_env_arg GRAD_ACCUM_STEPS --grad_accum_steps
# Optimizer (muon default, or adamw).
add_env_arg OPTIMIZER --optimizer
add_env_arg LEARNING_RATE --learning_rate
add_env_arg MUON_LR --muon_lr
add_env_arg MUON_MOMENTUM --muon_momentum
add_env_arg WEIGHT_DECAY --weight_decay
add_env_arg ADAM_BETA1 --adam_beta1
add_env_arg ADAM_BETA2 --adam_beta2
add_env_arg ADAM_EPS --adam_eps
add_env_arg LR_SCHEDULER --lr_scheduler
add_env_arg WARMUP_STEPS --warmup_steps
add_env_arg LR_DECAY_STEPS --lr_decay_steps
add_env_arg LR_DECAY_FRAC --lr_decay_frac
add_env_arg LR_MIN_RATIO --lr_min_ratio
add_env_arg MAX_GRAD_NORM --max_grad_norm
add_env_arg LABEL_SMOOTHING --label_smoothing
add_env_arg Z_LOSS_COEF --z_loss_coef
add_env_arg LOGIT_SOFTCAP --logit_softcap
add_env_arg EVAL_LABEL_SMOOTHING --eval_label_smoothing
add_env_arg NUM_WORKERS --num_workers
add_env_arg EVAL_NUM_WORKERS --eval_num_workers
add_env_arg EPOCH_NUM --epoch_num
add_env_arg MAX_STEPS --max_steps
add_env_arg EVAL_STEP --eval_step
add_env_arg EVAL_BATCHES --eval_batches
add_env_arg SAVE_STEP --save_step
add_env_arg EARLY_STOP --early_stop
add_env_arg VALIDATION_RATE --validation_rate
add_env_arg SHUFFLE_BUFFER --shuffle_buffer
add_env_arg PREFETCH_FACTOR --prefetch_factor
add_env_arg PRECISION --precision
add_env_arg SAVE_TOTAL_LIMIT --save_total_limit
# Task-native (guess coverage) eval hook.
add_enabled_flag EVAL_GUESSING --eval_guessing
add_env_arg GUESS_SAMPLES --guess_samples
add_env_arg GUESS_BATCH_SIZE --guess_batch_size
add_env_arg GUESS_TEMPERATURE --guess_temperature
add_env_arg PATTERN_WEIGHT_PATH --pattern_weight_path
add_env_arg PATTERN_WEIGHT_ALPHA --pattern_weight_alpha
add_env_arg PATTERN_WEIGHT_MIN --pattern_weight_min
add_env_arg PATTERN_WEIGHT_MAX --pattern_weight_max

# tie_embeddings is a store_true/store_false pair (default off).
if [ -n "${TIE_EMBEDDINGS+x}" ]; then
  if [ "$TIE_EMBEDDINGS" = "1" ]; then
    extra_args+=(--tie_embeddings)
  else
    extra_args+=(--no_tie_embeddings)
  fi
fi

if [ -n "${FUSED_ADAMW+x}" ]; then
  if [ "$FUSED_ADAMW" = "1" ]; then
    extra_args+=(--fused_adamw)
  else
    extra_args+=(--no_fused_adamw)
  fi
fi
add_enabled_flag GRADIENT_CHECKPOINTING --gradient_checkpointing
if [ -n "${COMPILE_MODEL+x}" ]; then
  if [ "$COMPILE_MODEL" = "1" ]; then
    extra_args+=(--compile_model --compile_mode "${COMPILE_MODE:-reduce-overhead}")
  else
    extra_args+=(--no_compile)
  fi
elif [ -n "${COMPILE_MODE:-}" ]; then
  extra_args+=(--compile_mode "$COMPILE_MODE")
fi
if [ "${SAVE_LAST_ON_EVAL:-1}" = "1" ]; then
  extra_args+=(--save_last_on_eval)
fi

# Build the vocabulary once (single process, before any torchrun fan-out).
if "$py" -c 'import pagpass_training' >/dev/null 2>&1; then
  "$py" -m pagpass_training.vocab --save_path "$vocab_path"
elif command -v uv >/dev/null 2>&1; then
  uv run pagpass-vocab --save_path "$vocab_path"
else
  "$py" -m pagpass_training.vocab --save_path "$vocab_path"
fi

train_common_args=(
  --dataset_path "$dataset_path"
  --vocabfile_path "$vocab_path"
  --model_path "$model_path"
  --log_path "$log_path"
  "${extra_args[@]}"
)

if [ "$ngpu" -gt 1 ] || [ "${NNODES:-1}" -gt 1 ]; then
  echo "Launching distributed training on ${ngpu} GPU(s) per node (torchrun)."
  rdzv_args=(--standalone)
  if [ "${NNODES:-1}" -gt 1 ]; then
    rdzv_args=(
      --nnodes "${NNODES}"
      --node_rank "${NODE_RANK:-0}"
      --master_addr "${MASTER_ADDR:-127.0.0.1}"
      --master_port "${MASTER_PORT:-29500}"
    )
  fi
  exec "$py" -m torch.distributed.run \
    "${rdzv_args[@]}" \
    --nproc_per_node="$ngpu" \
    "$train_script" \
    "${train_common_args[@]}"
else
  echo "Launching single-process training (1 GPU/CPU)."
  exec "$py" "$train_script" "${train_common_args[@]}"
fi
