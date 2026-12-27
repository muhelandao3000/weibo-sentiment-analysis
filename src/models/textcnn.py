"""TextCNN：多尺度卷积核 (2/3/4) + 最大池化 + Dropout 的中文短文本情感分类模型。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextCNN(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = config.EMBEDDING_DIM,
                 num_filters: int = config.NUM_FILTERS,
                 kernel_sizes=config.KERNEL_SIZES, dropout: float = config.DROPOUT,
                 num_classes: int = config.NUM_CLASSES, pad_idx: int = 0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.convs = nn.ModuleList([
            nn.Conv2d(1, num_filters, (k, embed_dim)) for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x):
        emb = self.embedding(x).unsqueeze(1)          # (B, 1, L, E)
        feats = [F.relu(conv(emb)).squeeze(3) for conv in self.convs]  # (B, F, L-k+1)
        pooled = [F.max_pool1d(f, f.size(2)).squeeze(2) for f in feats]  # (B, F)
        out = self.dropout(torch.cat(pooled, dim=1))  # (B, F*len(k))
        return self.fc(out)