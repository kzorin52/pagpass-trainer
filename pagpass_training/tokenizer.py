import json
from typing import List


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

    def encode_bytes(self, raw_line: bytes, max_len: int) -> List[int]:
        tokens = raw_line.strip(b" \r\n").split(b" ") if raw_line.strip(b" \r\n") else []
        ids = [self.bos_token_id]
        ids.extend(self.encoder_bytes.get(token, self.unk_token_id) for token in tokens)
        ids.append(self.eos_token_id)

        if len(ids) > max_len:
            ids = ids[:max_len]
            ids[-1] = self.eos_token_id
        return ids

