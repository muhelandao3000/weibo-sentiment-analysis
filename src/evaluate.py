"""模型评估：准确率/精确率/召回率/F1、混淆矩阵、预测样例导出。

直接运行本脚本 = 在测试集上评估训练好的 TextCNN，
输出 results/textcnn_metrics.json、confusion_matrix_textcnn.png、predictions.csv。
compute_metrics / plot_confusion_matrix 也被 baseline.py 复用。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from dataset import load_vocab, get_dataloader
from models.textcnn import TextCNN

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

CLASS_NAMES = ["负面", "正面"]


def compute_metrics(y_true, y_pred) -> dict:
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    report = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(p), 4),
        "recall_macro": round(float(r), 4),
        "f1_macro": round(float(f1), 4),
        "per_class": {
            name: {k: round(float(v), 4) for k, v in report[name].items()
                   if k in ("precision", "recall", "f1-score")}
            for name in CLASS_NAMES
        },
    }


def plot_confusion_matrix(y_true, y_pred, title: str, save_path: Path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], CLASS_NAMES)
    ax.set_yticks([0, 1], CLASS_NAMES)
    ax.set_xlabel("预测标签")
    ax.set_ylabel("真实标签")
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=14)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return cm


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = load_vocab()
    loader = get_dataloader("test", vocab, shuffle=False)

    ckpt = torch.load(config.RESULTS_DIR / "textcnn_best.pt",
                      map_location=device, weights_only=True)
    model = TextCNN(vocab_size=ckpt["vocab_size"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    y_true, y_pred, probs, texts = [], [], [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))
            prob = torch.softmax(logits, dim=1)[:, 1]
            y_true.extend(y.tolist())
            y_pred.extend(logits.argmax(1).cpu().tolist())
            probs.extend(prob.cpu().tolist())
    texts = loader.dataset.texts

    metrics = compute_metrics(y_true, y_pred)
    with open(config.RESULTS_DIR / "textcnn_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    cm = plot_confusion_matrix(y_true, y_pred, "TextCNN 测试集混淆矩阵",
                               config.RESULTS_DIR / "confusion_matrix_textcnn.png")

    df = pd.DataFrame({
        "text": texts,
        "true_label": y_true,
        "pred_label": y_pred,
        "prob_positive": [round(p, 4) for p in probs],
    })
    df["correct"] = df["true_label"] == df["pred_label"]
    df.to_csv(config.RESULTS_DIR / "predictions.csv", index=False, encoding="utf-8-sig")

    print("TextCNN 测试集指标:")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print("混淆矩阵:\n", cm)
    print(f"预测样例已保存到 {config.RESULTS_DIR / 'predictions.csv'}")


if __name__ == "__main__":
    main()