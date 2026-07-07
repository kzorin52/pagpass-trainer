import json
from typing import Dict, List

import torch


class StreamingCharTokenizer:
    def __init__(self, vocab_file: str):
        with open(vocab_file, encoding="utf-8") as vocab_handle:
            self.encoder = json.load(vocab_handle)

        self.decoder = {v: k for k, v in self.encoder.items()}
        self.bos_token_id = self.encoder["<BOS>"]
        self.eos_token_id = self.encoder["<EOS>"]
        self.sep_token_id = self.encoder["<SEP>"]
        self.pad_token_id = self.encoder["<PAD>"]
        self.unk_token_id = self.encoder["<UNK>"]
        self.encoder_bytes = {key.encode("ascii"): value for key, value in self.encoder.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.encoder)

    def encode_padded(self, text: str, max_len: int) -> Dict[str, torch.Tensor]:
        tokens = text.strip(" \r\n").split(" ") if text.strip(" \r\n") else []
        ids = [self.bos_token_id]
        ids.extend(self.encoder.get(token, self.unk_token_id) for token in tokens)
        ids.append(self.eos_token_id)

        if len(ids) > max_len:
            ids = ids[:max_len]
            ids[-1] = self.eos_token_id

        attention_len = len(ids)
        ids.extend([self.pad_token_id] * (max_len - len(ids)))
        attention_mask = [1] * attention_len + [0] * (max_len - attention_len)
        labels = [token_id if mask else -100 for token_id, mask in zip(ids, attention_mask)]

        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    def encode_bytes(self, raw_line: bytes, max_len: int) -> List[int]:
        tokens = raw_line.strip(b" \r\n").split(b" ") if raw_line.strip(b" \r\n") else []
        ids = [self.bos_token_id]
        ids.extend(self.encoder_bytes.get(token, self.unk_token_id) for token in tokens)
        ids.append(self.eos_token_id)

        if len(ids) > max_len:
            ids = ids[:max_len]
            ids[-1] = self.eos_token_id
        return ids

