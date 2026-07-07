import argparse
import json
import os
from collections import OrderedDict


def build_vocab(max_len: int):
    number = [(48, 57)]
    letter = [(65, 90), (97, 122)]
    special_char = [(33, 47), (58, 64), (91, 96), (123, 126)]

    vocab_dict = OrderedDict()
    index = 0
    for token in ["<BOS>", "<SEP>", "<EOS>", "<UNK>", "<PAD>"]:
        vocab_dict[token] = index
        index += 1

    for char_type in ["N", "L", "S"]:
        for length in range(max_len, 0, -1):
            vocab_dict[char_type + str(length)] = index
            index += 1

    for char_type in [number, letter, special_char]:
        for start, end in char_type:
            for value in range(start, end + 1):
                vocab_dict[chr(value)] = index
                index += 1

    return vocab_dict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_path", type=str, default="./tokenizer/vocab.json")
    parser.add_argument("--max_len", type=int, default=12)
    args = parser.parse_args()

    if os.path.isfile(args.save_path):
        return

    parent = os.path.dirname(args.save_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(args.save_path, "w", encoding="utf-8") as handle:
        json.dump(build_vocab(args.max_len), handle, indent=4)


if __name__ == "__main__":
    main()
