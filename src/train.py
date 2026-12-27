"""TextCNN 训练流程：固定随机种子 -> 训练 -> 每轮验证 -> 保存最优模型与训练历史。"""
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from dataset import load_vocab, get_dataloader
from models.textcnn import TextCNN
from evaluate import compute_metrics

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    for x, y in loader:
        logits = model(x.to(device))
        y_true.extend(y.tolist())
        y_pred.extend(logits.argmax(1).cpu().tolist())
    return compute_metrics(y_true, y_pred)


def main():
    set_seed(config.RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")

    vocab = load_vocab()
    train_loader = get_dataloader("train", vocab)
    val_loader = get_dataloader("val", vocab, shuffle=False)
    print(f"词表大小: {len(vocab)}，训练批次数: {len(train_loader)}")

    model = TextCNN(vocab_size=len(vocab)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    best_f1, history = -1.0, []
    for epoch in range(1, config.EPOCHS + 1):
        model.train()
        total_loss, n_batches = 0.0, 0
        start = time.time()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{config.EPOCHS}")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = total_loss / n_batches
        val_metrics = evaluate(model, val_loader, device)
        elapsed = time.time() - start
        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_accuracy": val_metrics["accuracy"],
            "val_f1_macro": val_metrics["f1_macro"],
            "time_sec": round(elapsed, 1),
        }
        history.append(record)
        print(f"Epoch {epoch}: train_loss={train_loss:.4f} "
              f"val_acc={val_metrics['accuracy']:.4f} "
              f"val_f1={val_metrics['f1_macro']:.4f} ({elapsed:.0f}s)")

        if val_metrics["f1_macro"] > best_f1:
            best_f1 = val_metrics["f1_macro"]
            torch.save({"state_dict": model.state_dict(), "vocab_size": len(vocab)},
                       config.RESULTS_DIR / "textcnn_best.pt")
            print(f"  -> 验证 F1 提升，已保存最优模型 (epoch {epoch})")

    with open(config.RESULTS_DIR / "train_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    print(f"训练完成，最优验证 F1 = {best_f1:.4f}")


if __name__ == "__main__":
    main()