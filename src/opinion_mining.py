"""观点词挖掘：基于训练集的正/负向特征词对数优势比（log-odds ratio）分析。

做法：统计每个词在正面/负面训练样本中的出现次数，计算平滑对数优势比
    score(w) = log( (count_pos(w) + 1) / (count_neg(w) + 1) )
在总频次 >= 40 且排除功能词后，分别取 score 最高/最低的各 20 个词作为
正面/负面观点词，输出 results/opinion_words.json 与 opinion_logodds.png。

与单纯词频统计相比，对数优势比能剔除“两边都常见”的转发模板词，
更聚焦于区分情感极性的观点词。运行: python src/opinion_mining.py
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
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

MIN_TOTAL = 40
TOP_K = 20

# 只过滤功能词/转发模板词，不使用任何情感词典，避免人工先验影响结果
FUNCTION_WORDS = {
    "回复", "转发", "微博", "我", "你", "他", "她", "它", "我们", "你们", "他们", "自己",
    "的", "了", "在", "是", "有", "没", "没有", "不", "也", "都", "就", "还", "很", "太",
    "和", "与", "及", "或", "但", "但是", "因为", "所以", "如果", "虽然", "而且", "而",
    "这", "那", "这个", "那个", "这些", "那些", "一个", "一下", "一次", "一种", "什么",
    "怎么", "为什么", "哪", "哪里", "谁", "吗", "呢", "吧", "啊", "呀", "哦", "啦", "嗯",
    "么", "着", "过", "地", "得", "把", "被", "让", "给", "对", "向", "从", "到", "于",
    "与", "之", "其", "所", "以", "为", "上", "下", "里", "中", "外", "个", "们", "等",
    "可以", "可能", "应该", "需要", "已经", "现在", "今天", "明天", "昨天", "时候", "时间",
    "知道", "觉得", "认为", "说", "看", "去", "来", "做", "想", "要", "能", "会", "去",
    "还有", "就是", "还是", "不是", "没有", "只是", "不过", "然后", "终于", "居然", "竟然",
    "大家", "各位", "童鞋", "小编", "朋友", "同学", "老师", "今天", "每天", "最近", "真的",
    "真是", "感觉", "发现", "表示", "希望", "支持", "关注", "分享", "评论", "点赞",
    "//", ":", "：", "，", "。", "！", "？", "、", "…", "～", "~", "（", "）", "(", ")",
}


def main():
    train_df = pd.read_csv(config.PROCESSED_DIR / "train.csv")
    counts = {}
    for label, name in [(1, "pos"), (0, "neg")]:
        c = Counter()
        for tokens in train_df.loc[train_df["label"] == label, "tokens"].fillna(""):
            c.update(t for t in str(tokens).split() if t not in FUNCTION_WORDS)
        counts[name] = c

    vocab = set(counts["pos"]) | set(counts["neg"])
    rows = []
    for w in vocab:
        cp, cn = counts["pos"].get(w, 0), counts["neg"].get(w, 0)
        total = cp + cn
        if total < MIN_TOTAL:
            continue
        score = float(np.log((cp + 1) / (cn + 1)))
        rows.append({
            "word": w, "pos_count": cp, "neg_count": cn, "total": total,
            "pos_rate": round(cp / total, 4), "log_odds": round(score, 4),
        })

    rows.sort(key=lambda r: r["log_odds"], reverse=True)
    positive = rows[:TOP_K]
    negative = sorted(rows[-TOP_K:], key=lambda r: r["log_odds"])  # 最负的在前

    result = {
        "method": "smoothed log-odds ratio on training set",
        "min_total": MIN_TOTAL,
        "positive_top": positive,
        "negative_top": negative,
    }
    with open(config.RESULTS_DIR / "opinion_words.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # 图：左右两个面板，分别展示正向/负向观点词及频次
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    pos_plot = positive[:15][::-1]
    neg_plot = negative[:15][::-1]  # negative 已按 log_odds 升序，最负的观点词排在最上方
    for ax, data, color, title in [
        (axes[0], pos_plot, "#2ecc71", "正面观点词 Top15（按对数优势比）"),
        (axes[1], neg_plot, "#e74c3c", "负面观点词 Top15（按对数优势比）"),
    ]:
        words = [r["word"] for r in data]
        vals = [r["total"] for r in data]
        y = np.arange(len(words))
        ax.barh(y, vals, color=color, alpha=0.9)
        ax.set_yticks(y, words)
        for i, r in enumerate(data):
            ax.text(vals[i] + max(vals) * 0.015, i,
                    f"{r['pos_rate'] * 100:.0f}% 正 | {r['total']}", va="center", fontsize=8)
        ax.set_xlim(0, max(vals) * 1.32)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("训练集出现次数（标注：正面占比 | 总频次）")
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("基于对数优势比的情感观点词挖掘（训练集 16,000 条）", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(config.RESULTS_DIR / "opinion_logodds.png", dpi=150)
    plt.close(fig)

    print("正面 Top10:", [(r["word"], r["pos_rate"], r["total"]) for r in positive[:10]])
    print("负面 Top10:", [(r["word"], r["pos_rate"], r["total"]) for r in negative[:10]])
    print(f"已保存 {config.RESULTS_DIR / 'opinion_words.json'} 与 opinion_logodds.png")


if __name__ == "__main__":
    main()
