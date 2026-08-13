"""
STEP 2: Dataset class
----------------------
Converts tokenized titles -> padded ID tensors.
Import this file from 04_train.py / 05_evaluate.py (don't run directly).
"""

import json
import torch
from torch.utils.data import Dataset

UNK_TOKEN = "<unk>"
PAD_TOKEN = "<pad>"


class NewsTitleDataset(Dataset):
    def __init__(self, df, vocab, max_len):
        self.tokens = df["tokens"].tolist()
        self.labels = df["label"].tolist()
        self.vocab = vocab
        self.max_len = max_len
        self.unk_id = vocab[UNK_TOKEN]
        self.pad_id = vocab[PAD_TOKEN]

    def __len__(self):
        return len(self.tokens)

    def encode(self, tokens):
        ids = [self.vocab.get(tok, self.unk_id) for tok in tokens]
        ids = ids[: self.max_len]
        length = len(ids)
        if length < self.max_len:
            ids = ids + [self.pad_id] * (self.max_len - length)
        return ids, max(length, 1)  # avoid zero-length sequences

    def __getitem__(self, idx):
        ids, length = self.encode(self.tokens[idx])
        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(length, dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


def load_vocab(path="vocab.json"):
    with open(path) as f:
        return json.load(f)


def load_config(path="config.json"):
    with open(path) as f:
        return json.load(f)
