"""Dataset / DataLoader：把分词文本转成词表 id 序列，截断/补齐到 MAX_LEN。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

PAD_IDX = 0
UNK_IDX = 1


def load_vocab(path=None):
    path = path or config.PROCESSED_DIR / "vocab.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def encode(tokens_str: str, vocab: dict, max_len: int = config.MAX_LEN) -> list:
    ids = [vocab.get(t, UNK_IDX) for t in tokens_str.split()][:max_len]
    ids += [PAD_IDX] * (max_len - len(ids))
    return ids


class WeiboDataset(Dataset):
    def __init__(self, split: str, vocab: dict):
        df = pd.read_csv(config.PROCESSED_DIR / f"{split}.csv")
        self.labels = df["label"].tolist()
        self.texts = df["cleaned"].tolist()
        self.ids = [encode(t, vocab) for t in df["tokens"]]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.ids[idx], dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


def get_dataloader(split: str, vocab: dict, batch_size: int = config.BATCH_SIZE,
                   shuffle: bool = None) -> DataLoader:
    dataset = WeiboDataset(split, vocab)
    if shuffle is None:
        shuffle = split == "train"
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)