"""Summarize a saved checkpoint: geometry, parameter count and training state.

    python -m pagpass_training.report --model_dir ./model/best-step

Optionally runs a small guess-coverage probe when a packed ``.val.bin`` is given.
"""

import argparse
import json
import os

import torch
from transformers import AutoConfig, AutoModelForCausalLM


def count_params(config) -> tuple:
    # Instantiate on the meta device: shapes only, no memory allocated.
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    total = 0
    embed = 0
    for name, param in model.named_parameters():
        total += param.numel()
        if "embed_tokens" in name.lower() or "lm_head" in name.lower():
            embed += param.numel()
    return total, embed


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize a PagPass checkpoint.")
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--val_bin", default=None, help="Packed *.val.bin for an optional guess-coverage probe.")
    parser.add_argument("--vocabfile_path", default="./tokenizer/vocab.json")
    parser.add_argument("--guess_samples", type=int, default=100_000)
    parser.add_argument("--guess_batch_size", type=int, default=4_096)
    parser.add_argument("--test_max_rows", type=int, default=500_000)
    args = parser.parse_args()

    config = AutoConfig.from_pretrained(args.model_dir)
    total, embed = count_params(config)
    non_embed = max(1, total - embed)

    print("== Checkpoint: {} ==".format(args.model_dir))
    print("arch:            {}".format(getattr(config, "model_type", "?")))
    print("hidden/layers/heads: {}/{}/{}".format(
        config.hidden_size, config.num_hidden_layers, config.num_attention_heads))
    print("kv_heads/head_dim:   {}/{}".format(
        getattr(config, "num_key_value_heads", "?"), getattr(config, "head_dim", "?")))
    print("intermediate_size:   {}".format(getattr(config, "intermediate_size", "?")))
    print("max_positions:       {}".format(getattr(config, "max_position_embeddings", "?")))
    print("params (total):      {:,}".format(total))
    print("params (non-embed):  {:,}".format(non_embed))
    print("FLOPs/token (6N):    {:.3e}".format(6.0 * non_embed))

    state_path = os.path.join(args.model_dir, "training_state.json")
    if os.path.isfile(state_path):
        with open(state_path, "r", encoding="utf-8") as handle:
            state = json.load(handle)
        print("-- training_state.json --")
        for key in [
            "global_step", "best_eval_loss", "bad_eval_count", "learning_rate",
            "lr_scheduler", "effective_batch_size", "precision", "auto_profile",
        ]:
            if key in state:
                print("{:20s} {}".format(key + ":", state[key]))
    else:
        print("(no training_state.json — weights-only checkpoint)")

    if args.val_bin:
        from .evaluate_guessing import guess_coverage, load_test_passwords
        from .tokenizer import StreamingCharTokenizer

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_dtype = torch.bfloat16 if device.type == "cuda" else None
        tokenizer = StreamingCharTokenizer(args.vocabfile_path)
        model = AutoModelForCausalLM.from_pretrained(args.model_dir).to(device).eval()
        width = getattr(config, "max_position_embeddings", 27)
        test = load_test_passwords(args.val_bin, tokenizer, width, args.test_max_rows)
        print("-- guess-coverage probe ({} samples vs {} test pw) --".format(
            args.guess_samples, len(test)))
        cov = guess_coverage(
            model, tokenizer, device, test,
            num_samples=args.guess_samples, batch_size=args.guess_batch_size,
            input_size=width, amp_dtype=amp_dtype,
        )
        print("coverage:  {:.4%}".format(cov["coverage"]))
        print("unique:    {:.0f}  valid_rate: {:.3f}".format(cov["unique"], cov["valid"]))


if __name__ == "__main__":
    main()
