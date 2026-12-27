"""传统机器学习基线：TF-IDF 特征 + 线性 SVM / 多项式朴素贝叶斯。

与 TextCNN 使用完全相同的训练/测试划分，保证对比公平。
运行: python src/models/baseline.py
输出: results/baseline_metrics.json、confusion_matrix_svm.png、confusion_matrix_nb.png
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # 项目根（config）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src（evaluate）
import config
from evaluate import compute_metrics, plot_confusion_matrix

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC


def main():
    train_df = pd.read_csv(config.PROCESSED_DIR / "train.csv")
    test_df = pd.read_csv(config.PROCESSED_DIR / "test.csv")
    y_train, y_test = train_df["label"], test_df["label"]

    # tokens 列已是空格分隔的分词结果，直接按空格切分，不再重复分词
    vectorizer = TfidfVectorizer(
        tokenizer=str.split, token_pattern=None, lowercase=False,
        min_df=config.MIN_FREQ, max_features=config.MAX_VOCAB_SIZE,
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(train_df["tokens"])
    X_test = vectorizer.transform(test_df["tokens"])
    print(f"TF-IDF 特征维度: {X_train.shape[1]}")

    models = {
        "svm": ("线性SVM", LinearSVC(random_state=config.RANDOM_SEED)),
        "naive_bayes": ("朴素贝叶斯", MultinomialNB()),
    }
    all_metrics = {}
    for key, (name, model) in models.items():
        start = time.time()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metrics = compute_metrics(y_test, y_pred)
        all_metrics[key] = metrics
        plot_confusion_matrix(y_test, y_pred, f"{name} 测试集混淆矩阵",
                              config.RESULTS_DIR / f"confusion_matrix_{key}.png")
        # 保存逐条预测，供 error_analysis.py 做分组误差分析（不参与任何训练/调参）
        pd.DataFrame({
            "text": test_df["cleaned"].fillna(""),
            "true_label": y_test.values,
            "pred_label": y_pred,
        }).to_csv(config.RESULTS_DIR / f"predictions_{key}.csv", index=False, encoding="utf-8-sig")
        print(f"{name}: acc={metrics['accuracy']:.4f} "
              f"f1={metrics['f1_macro']:.4f} ({time.time() - start:.1f}s)")

    with open(config.RESULTS_DIR / "baseline_metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)
    print(f"基线指标已保存到 {config.RESULTS_DIR / 'baseline_metrics.json'}")


if __name__ == "__main__":
    main()