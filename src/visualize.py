"""结果可视化：情感分布、句长分布、训练曲线、观点词词云/高频词、模型对比。

运行: python src/visualize.py （需先完成预处理、基线、训练与评估）
所有图保存到 results/，中文使用微软雅黑/黑体渲染。
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

FONT_CANDIDATES = [Path("C:/Windows/Fonts/msyh.ttc"), Path("C:/Windows/Fonts/simhei.ttf")]

# 观点词展示专用过滤：功能词与微博转发痕迹不是"观点"，仅影响词云/条形图，不影响模型特征
OPINION_EXCLUDE = {
    "回复", "是", "我", "你", "他", "她", "它", "有", "没", "没有", "不", "很", "太",
    "都", "就", "也", "还", "说", "看", "去", "来", "做", "想", "要", "能", "会",
    "可以", "啊", "吧", "了", "的", "在", "和", "与", "到", "个", "们", "这", "那",
    "什么", "怎么", "一下", "一个", "现在", "今天", "知道", "觉得", "啦", "呀", "哦",
    "嗯", "么", "吗", "呢", "就是", "还是", "因为", "所以", "但是", "如果", "虽然",
    "大家", "自己", "不是", "还有", "就是", "一次", "各位", "童鞋",
}


def find_font():
    for p in FONT_CANDIDATES:
        if p.exists():
            return str(p)
    return None


def plot_label_distribution():
    stats = json.loads((config.PROCESSED_DIR / "preprocess_stats.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    dist = stats["sample_label_dist"]
    axes[0].pie([dist["0"], dist["1"]], labels=["负面", "正面"], autopct="%1.1f%%",
                colors=["#e74c3c", "#2ecc71"], startangle=90)
    axes[0].set_title(f"抽样数据集情感分布（共 {stats['sample_total']} 条）")
    split = stats["split"]
    names = ["训练集", "验证集", "测试集"]
    values = [split["train"], split["val"], split["test"]]
    bars = axes[1].bar(names, values, color=["#3498db", "#9b59b6", "#f39c12"])
    axes[1].bar_label(bars)
    axes[1].set_title("数据集划分（8:1:1）")
    axes[1].set_ylabel("样本数")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "label_distribution.png", dpi=150)
    plt.close(fig)


def plot_token_len_hist():
    train_df = pd.read_csv(config.PROCESSED_DIR / "train.csv")
    lens = train_df["tokens"].str.split().map(len)
    coverage = (lens <= config.MAX_LEN).mean() * 100
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(lens, bins=range(0, int(lens.max()) + 2), color="#3498db", edgecolor="white")
    ax.axvline(config.MAX_LEN, color="#e74c3c", linestyle="--",
               label=f"MAX_LEN={config.MAX_LEN}（覆盖 {coverage:.1f}% 样本）")
    ax.set_xlabel("分词后 token 数")
    ax.set_ylabel("样本数")
    ax.set_title("训练集句长分布")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "token_len_hist.png", dpi=150)
    plt.close(fig)


def plot_training_curves():
    history = json.loads((config.RESULTS_DIR / "train_history.json").read_text(encoding="utf-8"))
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].plot(epochs, [h["train_loss"] for h in history], "o-", color="#e74c3c")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("训练损失")
    axes[0].set_title("TextCNN 训练损失曲线")
    axes[1].plot(epochs, [h["val_accuracy"] for h in history], "o-", label="验证准确率")
    axes[1].plot(epochs, [h["val_f1_macro"] for h in history], "s--", label="验证宏F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.8, 1.0)
    axes[1].set_title("TextCNN 验证集指标曲线")
    axes[1].legend()
    for ax in axes:
        ax.set_xticks(epochs)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "training_curves.png", dpi=150)
    plt.close(fig)


def class_word_counts():
    train_df = pd.read_csv(config.PROCESSED_DIR / "train.csv")
    counts = {}
    for label, name in [(0, "负面"), (1, "正面")]:
        counter = Counter()
        for tokens in train_df.loc[train_df["label"] == label, "tokens"]:
            counter.update(t for t in tokens.split() if t not in OPINION_EXCLUDE)
        counts[name] = counter
    return counts


def plot_wordclouds(counts):
    try:
        from wordcloud import WordCloud
    except ImportError:
        print("未安装 wordcloud，跳过词云（已用高频词条形图代替）")
        return
    font = find_font()
    if font is None:
        print("未找到中文字体，跳过词云")
        return
    for name, cmap, fname in [("正面", "Greens", "wordcloud_pos.png"),
                              ("负面", "Reds", "wordcloud_neg.png")]:
        wc = WordCloud(font_path=font, width=900, height=550, background_color="white",
                       max_words=150, colormap=cmap, random_state=config.RANDOM_SEED)
        wc.generate_from_frequencies(counts[name])
        wc.to_file(str(config.RESULTS_DIR / fname))


def plot_opinion_words_bar(counts):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    for ax, (name, color) in zip(axes, [("正面", "#2ecc71"), ("负面", "#e74c3c")]):
        top = counts[name].most_common(15)[::-1]
        words, freqs = zip(*top)
        ax.barh(words, freqs, color=color)
        ax.set_title(f"{name}情感高频观点词 Top15")
        ax.set_xlabel("词频")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "opinion_words_bar.png", dpi=150)
    plt.close(fig)


def plot_model_comparison():
    baseline = json.loads((config.RESULTS_DIR / "baseline_metrics.json").read_text(encoding="utf-8"))
    textcnn = json.loads((config.RESULTS_DIR / "textcnn_metrics.json").read_text(encoding="utf-8"))
    models = [("朴素贝叶斯", baseline["naive_bayes"]),
              ("线性SVM", baseline["svm"]),
              ("TextCNN", textcnn)]
    metric_keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    metric_names = ["准确率", "精确率(宏)", "召回率(宏)", "F1(宏)"]
    import numpy as np
    x = np.arange(len(metric_names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (name, m) in enumerate(models):
        values = [m[k] for k in metric_keys]
        bars = ax.bar(x + (i - 1) * width, values, width, label=name)
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.set_xticks(x, metric_names)
    ax.set_ylim(0.8, 1.0)
    ax.set_ylabel("得分")
    ax.set_title("测试集模型性能对比（2000 条）")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)


def plot_ablation():
    """表情处理消融实验：删除 vs 保留方括号表情（同批样本、同划分）。"""
    ablation = json.loads((config.RESULTS_DIR / "ablation_emoticon.json").read_text(encoding="utf-8"))
    models = ["SVM", "朴素贝叶斯"]
    drop = [ablation["删除表情_svm"]["accuracy"], ablation["删除表情_naive_bayes"]["accuracy"]]
    keep = [ablation["保留表情_svm"]["accuracy"], ablation["保留表情_naive_bayes"]["accuracy"]]
    x = [0, 1]
    width = 0.34
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    b1 = ax.bar([i - width / 2 for i in x], drop, width, label="删除方括号表情", color="#95a5a6")
    b2 = ax.bar([i + width / 2 for i in x], keep, width, label="保留为词 token", color="#2ecc71")
    ax.bar_label(b1, fmt="%.3f", fontsize=9)
    ax.bar_label(b2, fmt="%.3f", fontsize=9)
    for i in x:
        ax.annotate("", xy=(i + width / 2, keep[i] + 0.03), xytext=(i - width / 2, drop[i] + 0.03),
                    arrowprops=dict(arrowstyle="->", color="#e74c3c", lw=1.5))
        ax.text(i, keep[i] + 0.045, f"+{(keep[i] - drop[i]) * 100:.1f} pp",
                ha="center", color="#c0392b", fontsize=10, fontweight="bold")
    ax.set_xticks(x, models)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("测试集准确率")
    ax.set_title("表情处理消融实验（同批 20,000 样本、同 8:1:1 划分）")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "ablation_emoticon.png", dpi=150)
    plt.close(fig)


def main():
    plot_label_distribution()
    print("已生成 label_distribution.png")
    plot_token_len_hist()
    print("已生成 token_len_hist.png")
    plot_training_curves()
    print("已生成 training_curves.png")
    counts = class_word_counts()
    plot_wordclouds(counts)
    print("已生成词云（若环境支持）")
    plot_opinion_words_bar(counts)
    print("已生成 opinion_words_bar.png")
    plot_model_comparison()
    print("已生成 model_comparison.png")
    plot_ablation()
    print("已生成 ablation_emoticon.png")


if __name__ == "__main__":
    main()