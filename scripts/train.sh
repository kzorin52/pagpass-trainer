#!/usr/bin/env bash
set -euo pipefail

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

if [ -x "${VENV_PATH:-.venv}/bin/pagpass-train" ]; then
  run_prefix=("${VENV_PATH:-.venv}/bin")
  vocab_cmd=("${run_prefix[0]}/pagpass-vocab")
  train_cmd=("${run_prefix[0]}/pagpass-train")
elif "${PYTHON_BIN:-python3}" - <<'PY' >/dev/null 2>&1
import pagpass_training
PY
then
  python_bin="${PYTHON_BIN:-python3}"
  vocab_cmd=("$python_bin" -m pagpass_training.vocab)
  train_cmd=("$python_bin" -m pagpass_training.cli)
elif command -v uv >/dev/null 2>&1; then
  vocab_cmd=(uv run pagpass-vocab)
  train_cmd=(uv run pagpass-train)
else
  vocab_cmd=(python -m pagpass_training.vocab)
  train_cmd=(python -m pagpass_training.cli)
fi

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
add_env_arg INPUT_SIZE --input_size
add_env_arg EMBED_SIZE --embed_size
add_env_arg LAYER_NUM --layer_num
add_env_arg HEAD_NUM --head_num
add_env_arg BATCH_SIZE --batch_size
add_env_arg GRAD_ACCUM_STEPS --grad_accum_steps
add_env_arg LEARNING_RATE --learning_rate
add_env_arg WEIGHT_DECAY --weight_decay
add_env_arg ADAM_BETA1 --adam_beta1
add_env_arg ADAM_BETA2 --adam_beta2
add_env_arg ADAM_EPS --adam_eps
add_env_arg LR_SCHEDULER --lr_scheduler
add_env_arg WARMUP_STEPS --warmup_steps
add_env_arg LR_DECAY_STEPS --lr_decay_steps
add_env_arg LR_MIN_RATIO --lr_min_ratio
add_env_arg MAX_GRAD_NORM --max_grad_norm
add_env_arg LABEL_SMOOTHING --label_smoothing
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
add_env_arg PATTERN_WEIGHT_PATH --pattern_weight_path
add_env_arg PATTERN_WEIGHT_ALPHA --pattern_weight_alpha
add_env_arg PATTERN_WEIGHT_MIN --pattern_weight_min
add_env_arg PATTERN_WEIGHT_MAX --pattern_weight_max

if [ -n "${FUSED_ADAMW+x}" ]; then
  if [ "$FUSED_ADAMW" = "1" ]; then
    extra_args+=(--fused_adamw)
  else
    extra_args+=(--no_fused_adamw)
  fi
fi
add_enabled_flag GRADIENT_CHECKPOINTING --gradient_checkpointing
if [ "${COMPILE_MODEL:-0}" = "1" ]; then
  extra_args+=(--compile_model --compile_mode "${COMPILE_MODE:-reduce-overhead}")
fi
if [ "${SAVE_LAST_ON_EVAL:-1}" = "1" ]; then
  extra_args+=(--save_last_on_eval)
fi

"${vocab_cmd[@]}" --save_path "$vocab_path"
"${train_cmd[@]}" \
  --dataset_path "$dataset_path" \
  --vocabfile_path "$vocab_path" \
  --model_path "$model_path" \
  --log_path "$log_path" \
  "${extra_args[@]}"
