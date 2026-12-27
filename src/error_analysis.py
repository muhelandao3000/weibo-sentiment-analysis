"""误差分析：按句长、表情信号类型分组统计三个模型的错误率，并导出 TextCNN 误判样例。

输入（均由前序脚本生成）：
  results/predictions.csv               TextCNN 逐条预测（含正面概率）
  results/predictions_svm.csv           线性 SVM 逐条预测
  results/predictions_naive_bayes.csv   朴素贝叶斯逐条预测
  data/processed/test.csv               测试集分词结果（用于句长与表情 token 判定）
输出：
  results/error_analysis.json
  results/misclassified_examples.csv
  results/error_analysis.png

运行: python src/error_analysis.py
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def load_emoji_tokens():
    """从原始语料中提取方括号表情内部文字，作为表情 token 集合。"""
    raw = pd.read_csv(config.RAW_DATA, usecols=["review"])
    counter = Counter()
    for text in raw["review"].astype(str):
        counter.update(m.group(0)[1:-1] for m in re.finditer(r"\[[^\[\]]{1,8}\]", text))
    # 只保留在预处理中被转为 token 的高频表情词（与 analyze_emoticons.py 保持一致）
    return {w for w, c in counter.items() if c >= 20}, counter


def main():
    test_df = pd.read_csv(config.PROCESSED_DIR / "test.csv")
    preds = {
        "朴素贝叶斯": pd.read_csv(config.RESULTS_DIR / "predictions_naive_bayes.csv"),
        "线性SVM": pd.read_csv(config.RESULTS_DIR / "predictions_svm.csv"),
        "TextCNN": pd.read_csv(config.RESULTS_DIR / "predictions.csv"),
    }
    y_true = test_df["label"].values
    tokens = test_df["tokens"].fillna("").astype(str)
    lengths = tokens.str.split().map(len)
    emo_words, emo_counter = load_emoji_tokens()

    # 表情极性词典：以全量语料中该表情的多数标签为准（仅用于分组诊断）
    raw = pd.read_csv(config.RAW_DATA)
    raw["emos"] = raw["review"].astype(str).map(lambda t: re.findall(r"\[[^\[\]]{1,8}\]", t))
    polarity = {}
    for w in emo_words:
        mask = raw["emos"].map(lambda L: any(x[1:-1] == w for x in L))
        if mask.sum() >= 100:
            polarity[w] = 1 if raw.loc[mask, "label"].mean() > 0.5 else 0

    def emoji_group(tok_str):
        toks = [t for t in tok_str.split() if t in emo_words]
        if not toks:
            return "无表情token"
        flags = {polarity[t] for t in toks if t in polarity}
        if flags == {1}:
            return "仅正向表情"
        if flags == {0}:
            return "仅负向表情"
        if flags == {0, 1}:
            return "正负表情混合"
        return "无极性表情"

    groups = tokens.map(emoji_group)
    length_bucket = pd.cut(lengths, bins=[0, 10, 20, 30, 40, 1000],
                           labels=["≤10", "11-20", "21-30", "31-40", ">40"])

    summary = {
        "test_size": int(len(test_df)),
        "emoji_group_counts": {str(k): int(v) for k, v in groups.value_counts().items()},
        "length_bucket_counts": {str(k): int(v) for k, v in length_bucket.value_counts().sort_index().items()},
        "models": {},
    }
    for name, df in preds.items():
        pred = df["pred_label"].values
        wrong = pred != y_true
        model_info = {
            "errors": int(wrong.sum()),
            "accuracy": round(float((~wrong).mean()), 4),
            "error_by_emoji_group": {
                str(k): {
                    "n": int((groups == k).sum()),
                    "errors": int(wrong[(groups == k).values].sum()),
                    "error_rate": round(float(wrong[(groups == k).values].mean()), 4),
                } for k in ["仅正向表情", "仅负向表情", "正负表情混合", "无表情token", "无极性表情"]
                if (groups == k).sum() > 0
            },
            "error_by_length": {
                str(k): {
                    "n": int((length_bucket == k).sum()),
                    "errors": int(wrong[(length_bucket == k).values].sum()),
                    "error_rate": round(float(wrong[(length_bucket == k).values].mean()), 4),
                } for k in length_bucket.cat.categories if (length_bucket == k).sum() > 0
            },
        }
        summary["models"][name] = model_info

    # TextCNN 置信度与误判样例
    cnn = preds["TextCNN"].copy()
    cnn["n_tokens"] = lengths.values
    cnn["emoji_group"] = groups.values
    cnn["confidence"] = np.maximum(cnn["prob_positive"], 1 - cnn["prob_positive"])
    cnn["correct"] = cnn["true_label"] == cnn["pred_label"]
    summary["textcnn_confidence"] = {
        "mean_correct": round(float(cnn.loc[cnn["correct"], "confidence"].mean()), 4),
        "mean_wrong": round(float(cnn.loc[~cnn["correct"], "confidence"].mean()), 4),
        "wrong_above_0.9": int(((~cnn["correct"]) & (cnn["confidence"] >= 0.9)).sum()),
        "wrong_below_0.6": int(((~cnn["correct"]) & (cnn["confidence"] < 0.6)).sum()),
    }
    errors = cnn[~cnn["correct"]].sort_values("confidence", ascending=False)
    errors[["text", "true_label", "pred_label", "prob_positive", "confidence", "n_tokens", "emoji_group"]].to_csv(
        config.RESULTS_DIR / "misclassified_examples.csv", index=False, encoding="utf-8-sig")

    with open(config.RESULTS_DIR / "error_analysis.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 图：三个面板
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    colors = {"朴素贝叶斯": "#3498db", "线性SVM": "#f39c12", "TextCNN": "#2ecc71"}

    # (a) 不同表情信号分组的错误率
    group_order = [g for g in ["仅正向表情", "仅负向表情", "正负表情混合", "无表情token"] if (groups == g).sum() > 0]
    x = np.arange(len(group_order))
    width = 0.26
    for i, (name, df) in enumerate(preds.items()):
        wrong = df["pred_label"].values != y_true
        vals = [wrong[(groups == g).values].mean() * 100 for g in group_order]
        bars = axes[0].bar(x + (i - 1) * width, vals, width, label=name, color=colors[name])
        axes[0].bar_label(bars, fmt="%.1f", fontsize=8)
    axes[0].set_xticks(x, group_order, fontsize=9)
    axes[0].set_ylabel("错误率 (%)")
    axes[0].set_title("(a) 按表情信号分组的错误率")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    # (b) 不同句长分组的错误率
    bucket_order = [b for b in ["≤10", "11-20", "21-30", "31-40", ">40"] if (length_bucket == b).sum() > 0]
    for name, df in preds.items():
        wrong = df["pred_label"].values != y_true
        vals = [wrong[(length_bucket == b).values].mean() * 100 for b in bucket_order]
        axes[1].plot(range(len(bucket_order)), vals, "o-", label=name, color=colors[name])
    axes[1].set_xticks(range(len(bucket_order)), bucket_order)
    axes[1].set_xlabel("分词后长度（token 数）")
    axes[1].set_ylabel("错误率 (%)")
    axes[1].set_title("(b) 按句长分组的错误率")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    # (c) TextCNN 正确/错误样本的置信度分布
    bins = np.linspace(0.5, 1.0, 21)
    axes[2].hist(cnn.loc[cnn["correct"], "confidence"], bins=bins, alpha=0.65, label="预测正确",
                 color="#2ecc71", density=True)
    axes[2].hist(cnn.loc[~cnn["correct"], "confidence"], bins=bins, alpha=0.65, label="预测错误",
                 color="#e74c3c", density=True)
    axes[2].set_xlabel("TextCNN 置信度 max(p, 1-p)")
    axes[2].set_ylabel("密度")
    axes[2].set_title("(c) TextCNN 置信度分布")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "error_analysis.png", dpi=150)
    plt.close(fig)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"误判样例 {len(errors)} 条已保存到 results/misclassified_examples.csv")
    print("置信度最高的 5 条误判：")
    for _, r in errors.head(5).iterrows():
        print(f"  true={r['true_label']} pred={r['pred_label']} p_pos={r['prob_positive']:.2f} | {str(r['text'])[:70]}")


if __name__ == "__main__":
    main()
