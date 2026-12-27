"""表情与标签相关性分析 + 仅表情词特征对照实验。

背景：误差分析发现微博情感标签与方括号表情高度相关（如 [哈哈]、[泪]、[怒]）。
本脚本做三件可复现的分析：
1. 统计表情出现情况、Top 表情的正负向比例，输出 results/emoticon_stats.json 与图 emoticon_polarity.png；
2. 诊断性上界：用全量语料统计每个表情的多数极性，再按“表情多数投票”还原标签，
   衡量标签在多大程度上可由表情直接决定（注意：该规则使用了全量标签，仅用于诊断，不作为预测模型）；
3. 合法对照：仅保留由方括号表情转换而来的词 token 作为特征，在同一 8:1:1 划分上训练 TF-IDF + 线性 SVM，
   检验“只用表情、不看正文”能达到多少准确率，输出 results/emoticon_only_metrics.json。

运行: python src/analyze_emoticons.py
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

RE_EMOTICON = re.compile(r"\[[^\[\]]{1,8}\]")
MIN_EMOTICON_FREQ = 100   # 统计单个表情极性时的最低出现次数
RULE_MIN_FREQ = 100       # 多数投票规则使用的最低出现次数
MIN_EMO_TOKEN_FREQ = 20   # 构造“表情词表”时的最低出现次数


def main():
    df = pd.read_csv(config.RAW_DATA)
    df["emoticons"] = df["review"].astype(str).map(RE_EMOTICON.findall)
    df["n_emo"] = df["emoticons"].map(len)

    counter = Counter(e for lst in df["emoticons"] for e in lst)
    total = len(df)
    with_any = int((df["n_emo"] > 0).sum())

    # 1) 高频表情及其正负向比例
    top_rows = []
    for emo, cnt in counter.most_common(30):
        sub = df[df["emoticons"].map(lambda L: emo in L)]
        top_rows.append({
            "emoticon": emo,
            "count": int(cnt),
            "samples": int(len(sub)),
            "positive_rate": round(float(sub["label"].mean()), 4),
        })

    def stats_for(keyword):
        mask = df["emoticons"].map(lambda L: any(keyword == e.strip("[]") or keyword in e for e in L))
        sub = df[mask]
        return {
            "samples": int(len(sub)),
            "positive": int((sub["label"] == 1).sum()),
            "negative": int((sub["label"] == 0).sum()),
            "positive_rate": round(float(sub["label"].mean()), 4),
            "negative_rate": round(float(1 - sub["label"].mean()), 4),
        }

    key_emoticons = {k: stats_for(k) for k in ["哈哈", "泪", "怒", "抓狂", "嘻嘻", "鼓掌", "衰", "晕", "蜡烛"]}
    negative_group = df["emoticons"].map(
        lambda L: any(any(k in e for k in ("泪", "怒", "抓狂")) for e in L))
    neg_group_stats = {
        "samples": int(negative_group.sum()),
        "positive_rate": round(float(df.loc[negative_group, "label"].mean()), 4),
        "negative_rate": round(float(1 - df.loc[negative_group, "label"].mean()), 4),
    }

    # 2) 诊断性上界：表情多数投票规则（使用全量标签统计表情极性）
    polarity = {}
    for emo, cnt in counter.items():
        if cnt < RULE_MIN_FREQ:
            continue
        sub = df[df["emoticons"].map(lambda L: emo in L)]
        polarity[emo] = 1 if sub["label"].mean() > 0.5 else 0

    def rule_predict(lst):
        pos = sum(1 for e in lst if polarity.get(e, 0.5) == 1.0)
        neg = sum(1 for e in lst if polarity.get(e, 0.5) == 0.0)
        if pos == neg:
            return -1  # 弃权（表情正负数量相同）
        return 1 if pos > neg else 0

    rule_pred = df["emoticons"].map(rule_predict)
    covered = rule_pred >= 0
    rule_stats = {
        "emoticon_lexicon_size": len(polarity),
        "coverage": round(float(covered.mean()), 4),
        "covered_samples": int(covered.sum()),
        "accuracy_on_covered": round(float((rule_pred[covered] == df.loc[covered, "label"]).mean()), 4),
        "errors_on_covered": int((rule_pred[covered] != df.loc[covered, "label"]).sum()),
        "note": "使用全量标签统计表情多数极性，仅用于诊断标签与表情的相关程度，不是合法预测模型",
    }

    stats = {
        "total_reviews": int(total),
        "positive_total": int((df["label"] == 1).sum()),
        "negative_total": int((df["label"] == 0).sum()),
        "reviews_with_any_emoticon": with_any,
        "any_emoticon_rate": round(with_any / total, 4),
        "unique_emoticons": len(counter),
        "emoticons_per_review_mean": round(float(df["n_emo"].mean()), 2),
        "emoticons_per_review_max": int(df["n_emo"].max()),
        "top30_emoticons": top_rows,
        "key_emoticons": key_emoticons,
        "negative_group_leidonu_kuang": neg_group_stats,
        "majority_vote_rule": rule_stats,
    }

    # 3) 仅表情词特征的合法对照：与主实验同一训练/测试划分
    emo_words = {e[1:-1] for e, c in counter.items() if c >= MIN_EMO_TOKEN_FREQ}

    def keep_emo_tokens(tokens_series):
        out = []
        for s in tokens_series.fillna(""):
            toks = [t for t in str(s).split() if t in emo_words]
            out.append(" ".join(toks))
        return pd.Series(out, index=tokens_series.index)

    train_df = pd.read_csv(config.PROCESSED_DIR / "train.csv")
    test_df = pd.read_csv(config.PROCESSED_DIR / "test.csv")
    Xtr_txt = keep_emo_tokens(train_df["tokens"])
    Xte_txt = keep_emo_tokens(test_df["tokens"])
    vectorizer = TfidfVectorizer(
        tokenizer=str.split, token_pattern=None, lowercase=False,
        min_df=1, sublinear_tf=True,
    )
    Xtr = vectorizer.fit_transform(Xtr_txt)
    Xte = vectorizer.transform(Xte_txt)
    clf = LinearSVC(random_state=config.RANDOM_SEED)
    clf.fit(Xtr, train_df["label"])
    pred = clf.predict(Xte)
    emo_only = {
        "candidate_emoji_tokens": len(emo_words),
        "tfidf_features": int(Xtr.shape[1]),
        "train_nonempty_rate": round(float((Xtr_txt.str.len() > 0).mean()), 4),
        "test_nonempty_rate": round(float((Xte_txt.str.len() > 0).mean()), 4),
        "accuracy": round(float(accuracy_score(test_df["label"], pred)), 4),
        "f1_macro": round(float(f1_score(test_df["label"], pred, average="macro")), 4),
        "note": "仅使用由方括号表情转换得到的词 token，不使用正文其他词；同一 8:1:1 划分与随机种子 42",
    }
    stats["emoticon_only_svm"] = emo_only

    with open(config.RESULTS_DIR / "emoticon_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    with open(config.RESULTS_DIR / "emoticon_only_metrics.json", "w", encoding="utf-8") as f:
        json.dump(emo_only, f, ensure_ascii=False, indent=2)

    # 图：Top 18 表情的正负向占比（堆叠条形图）
    top = top_rows[:18][::-1]
    labels = [f"{r['emoticon']}  (n={r['count']})" for r in top]
    pos = [r["positive_rate"] for r in top]
    neg = [1 - p for p in pos]
    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    y = np.arange(len(top))
    ax.barh(y, pos, color="#2ecc71", label="正面占比")
    ax.barh(y, neg, left=pos, color="#e74c3c", label="负面占比")
    for i, p in enumerate(pos):
        ax.text(0.5 if p > 0.12 else p + 0.01, i, f"{p * 100:.1f}%", va="center",
                ha="center" if p > 0.12 else "left", color="white" if p > 0.12 else "#2c3e50",
                fontsize=8.5)
    ax.set_yticks(y, labels, fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_xlabel("该表情出现时对应微博的标签占比")
    ax.set_title("高频方括号表情与情感标签的对应关系（Top 18）")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "emoticon_polarity.png", dpi=150)
    plt.close(fig)

    print(json.dumps({k: v for k, v in stats.items() if k != "top30_emoticons"}, ensure_ascii=False, indent=2))
    print("Top10 表情:", [(r["emoticon"], r["count"], r["positive_rate"]) for r in top_rows[:10]])
    print(f"已保存 {config.RESULTS_DIR / 'emoticon_stats.json'}、emoticon_polarity.png、emoticon_only_metrics.json")


if __name__ == "__main__":
    main()
