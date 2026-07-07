import argparse

from .trainer import train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--vocabfile_path", type=str, default="./tokenizer/vocab.json")
    parser.add_argument("--model_path", type=str, default="./model/")
    parser.add_argument("--resume_from", type=str, default=None)
    parser.add_argument("--reset_best_on_resume", action="store_true")
    parser.add_argument("--log_path", type=str, default="./log/")
    parser.add_argument("--random_seed", type=int, default=42)
    parser.add_argument("--auto_tune", dest="auto_tune", action="store_true", default=True)
    parser.add_argument("--no_auto_tune", dest="auto_tune", action="store_false")
    parser.add_argument(
        "--auto_profile",
        choices=["balanced", "throughput", "quality"],
        default="balanced",
    )
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--eval_num_workers", type=int, default=None)
    parser.add_argument("--arch", choices=["qwen3", "llama"], default=None)
    parser.add_argument("--input_size", type=int, default=None)
    parser.add_argument("--embed_size", type=int, default=None)
    parser.add_argument("--layer_num", type=int, default=None)
    parser.add_argument("--head_num", type=int, default=None)
    parser.add_argument("--kv_head_num", type=int, default=None)
    parser.add_argument("--intermediate_size", type=int, default=None)
    parser.add_argument("--rope_theta", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--tie_embeddings", dest="tie_embeddings", action="store_true", default=None)
    parser.add_argument("--no_tie_embeddings", dest="tie_embeddings", action="store_false")
    parser.add_argument("--epoch_num", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--initial_step", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--grad_accum_steps", type=int, default=None)
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--muon_lr", type=float, default=None)
    parser.add_argument("--muon_momentum", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--adam_beta1", type=float, default=None)
    parser.add_argument("--adam_beta2", type=float, default=None)
    parser.add_argument("--adam_eps", type=float, default=None)
    parser.add_argument("--fused_adamw", dest="fused_adamw", action="store_true", default=None)
    parser.add_argument("--no_fused_adamw", dest="fused_adamw", action="store_false")
    parser.add_argument("--lr_scheduler", choices=["constant", "cosine", "wsd"], default=None)
    parser.add_argument("--warmup_steps", type=int, default=None)
    parser.add_argument("--lr_decay_steps", type=int, default=None)
    parser.add_argument("--lr_decay_frac", type=float, default=None)
    parser.add_argument("--lr_min_ratio", type=float, default=None)
    parser.add_argument("--max_grad_norm", type=float, default=None)
    parser.add_argument("--label_smoothing", type=float, default=None)
    parser.add_argument("--z_loss_coef", type=float, default=None)
    parser.add_argument("--logit_softcap", type=float, default=None)
    parser.add_argument("--eval_label_smoothing", type=float, default=None)
    parser.add_argument("--pattern_weight_path", type=str, default=None)
    parser.add_argument("--pattern_weight_alpha", type=float, default=0.0)
    parser.add_argument("--pattern_weight_min", type=float, default=0.25)
    parser.add_argument("--pattern_weight_max", type=float, default=4.0)
    parser.add_argument("--eval_step", type=int, default=None)
    parser.add_argument("--eval_batches", type=int, default=None)
    parser.add_argument("--eval_guessing", action="store_true")
    parser.add_argument("--guess_samples", type=int, default=200_000)
    parser.add_argument("--guess_batch_size", type=int, default=4_096)
    parser.add_argument("--guess_temperature", type=float, default=1.0)
    parser.add_argument("--save_step", type=int, default=None)
    parser.add_argument("--save_last_on_eval", action="store_true")
    parser.add_argument("--early_stop", type=int, default=None)
    parser.add_argument("--validation_rate", type=float, default=None)
    parser.add_argument("--shuffle_buffer", type=int, default=None)
    parser.add_argument("--prefetch_factor", type=int, default=None)
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default=None)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--compile_model", dest="compile_model", action="store_true", default=None)
    parser.add_argument("--no_compile", dest="compile_model", action="store_false")
    parser.add_argument(
        # "default" is robust with this train/eval loop. "reduce-overhead"
        # (CUDA graphs) can be faster but reuses static output buffers, which
        # breaks when the model output is consumed by an external loss/backward
        # and the same compiled module is reused for eval -> use with care.
        "--compile_mode",
        choices=["default", "reduce-overhead", "max-autotune"],
        default="default",
    )
    parser.add_argument("--save_total_limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
