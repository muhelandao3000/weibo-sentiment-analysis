"""对照实验（消融）：方括号表情 删除 vs 保留为词 token。

同一批分层抽样样本、同一 8:1:1 划分、同一 TF-IDF 配置，
仅改变表情处理方式，分别训练 线性SVM / 朴素贝叶斯 并在测试集评估。
运行: python src/ablation_emoticon.py
输出: results/ablation_emoticon.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from data_preprocess import clean_text, load_stopwords, tokenize, stratified_sample
from evaluate import compute_metrics

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from tqdm import tqdm


def main():
    df = pd.read_csv(config.RAW_DATA)
    df["cleaned"] = df["review"].astype(str).map(lambda t: clean_text(t, keep_emoticon=True))
    df = df[df["cleaned"].str.len() > 0]
    sampled = stratified_sample(df, config.SAMPLE_SIZE, config.RANDOM_SEED)
    stopwords = load_stopwords()

    print("对同一批样本分别生成 删表情/保留表情 两种分词结果...")
    tqdm.pandas(desc="保留表情")
    sampled["tok_keep"] = sampled["cleaned"].progress_apply(
        lambda t: " ".join(tokenize(t, stopwords)))
    tqdm.pandas(desc="删除表情")
    sampled["tok_drop"] = sampled["review"].astype(str).map(
        lambda t: clean_text(t, keep_emoticon=False)).progress_apply(
        lambda t: " ".join(tokenize(t, stopwords)))

    # 两种变体都非空的样本才进入对比，保证完全相同的样本集合
    sampled = sampled[(sampled["tok_keep"].str.len() > 0) & (sampled["tok_drop"].str.len() > 0)]
    per_class = config.SAMPLE_SIZE // 2
    data = pd.concat([g.head(per_class) for _, g in sampled.groupby("label")])
    data = data.sample(frac=1.0, random_state=config.RANDOM_SEED).reset_index(drop=True)
    print(f"对比样本数: {len(data)}")

    train_df, temp_df = train_test_split(
        data, test_size=1 - config.TRAIN_RATIO,
        stratify=data["label"], random_state=config.RANDOM_SEED)
    _, test_df = train_test_split(
        temp_df, test_size=config.TEST_RATIO / (config.VAL_RATIO + config.TEST_RATIO),
        stratify=temp_df["label"], random_state=config.RANDOM_SEED)

    results = {}
    for variant, name in [("tok_drop", "删除表情"), ("tok_keep", "保留表情")]:
        vectorizer = TfidfVectorizer(
            tokenizer=str.split, token_pattern=None, lowercase=False,
            min_df=config.MIN_FREQ, max_features=config.MAX_VOCAB_SIZE,
            sublinear_tf=True)
        X_train = vectorizer.fit_transform(train_df[variant])
        X_test = vectorizer.transform(test_df[variant])
        for key, model in [("svm", LinearSVC(random_state=config.RANDOM_SEED)),
                           ("naive_bayes", MultinomialNB())]:
            model.fit(X_train, train_df["label"])
            y_pred = model.predict(X_test)
            metrics = compute_metrics(test_df["label"], y_pred)
            results[f"{name}_{key}"] = metrics
            print(f"{name} + {key}: acc={metrics['accuracy']:.4f} f1={metrics['f1_macro']:.4f}")

    with open(config.RESULTS_DIR / "ablation_emoticon.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"对照实验结果已保存到 {config.RESULTS_DIR / 'ablation_emoticon.json'}")


if __name__ == "__main__":
    main()