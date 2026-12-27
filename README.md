# 社交媒体文本观点挖掘与情感倾向分析（微博）

> 人工智能（深度学习）课程综合大作业 · 小组成员：组长，组员（ME），共两人

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.16.0-EE4C2C?logo=pytorch&logoColor=white)]()
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?logo=scikitlearn&logoColor=white)]()
[![License](https://img.shields.io/badge/Use-Edu Only-lightgrey)]()

**代码仓库地址**：<https://github.com/muhelandao3000/weibo-sentiment-analysis>

---

## 1. 项目简介

本项目面向中文社交媒体短文本，基于开源微博情感数据集 `weibo_senti_100k`，完成从**数据探索与预处理 → 传统机器学习基线 → TextCNN 深度模型 → 观点挖掘与可视化 → 误差分析**的完整情感分析流程。

- **任务**：微博文本情感极性二分类（`1` 正面 / `0` 负面），并挖掘正、负面语料中的高频观点词与特征观点词。
- **数据**：`weibo_senti_100k` 全量 119,988 条。正则清洗后按类别分层抽样 **20,000 条**（正负各 10,000），按 **8:1:1** 分层划分为训练 16,000 / 验证 2,000 / 测试 2,000，随机种子固定为 `42`。
- **模型**：
  - 基线：TF-IDF + 多项式朴素贝叶斯（NB）、TF-IDF + 线性支持向量机（LinearSVC）；
  - 深度模型：TextCNN（多尺度卷积核 2/3/4、嵌入维度 128、每种卷积核 128 个、Dropout 0.5）；
  - 展望：BERT 微调（受 CPU 环境限制未实施，报告第 9 章给出方案）。
- **自主设计/改进（核心）**：
  1. **表情即信号**：通过数据探索发现 119,988 条微博**全部都含有方括号表情**，且标签与表情高度相关（含 `[哈哈]` 的微博 89.06% 为正面，含 `[泪/怒/抓狂]` 的 96.82% 为负面），数据集标签本质上由表情远程监督得到。常规"去噪"流程会删除表情，导致模型损失最强信号；本项目将 `[哈哈]` 等表情**转换为普通词 token 保留**，并设计同批样本、同划分的消融实验验证：SVM 准确率由 **67.70% → 97.60%**（+29.9 个百分点），NB 由 **71.90% → 86.85%**（+15.0 个百分点）。
  2. **表情捷径诊断**：仅保留由表情转换而来的词 token（170 个候选词，TF-IDF 后 126 维）训练线性 SVM，测试集准确率达到 **98.00%**，甚至高于使用全文的 97.25%，从实证上说明该数据集存在明显的"表情捷径"。
  3. **情感感知停用词表**：409 词自定义停用词表，刻意保留否定词（不、没、没有……）、程度副词（很、太、非常……）与带情感色彩的数字（666、233），避免通用停用词表破坏情感极性信号。
  4. **观点词挖掘**：除词频统计与词云外，引入**平滑对数优势比（log-odds ratio）** 提取正/负向特征观点词，降低"两边都常见"的转发模板词干扰。
  5. **系统性误差分析**：按表情信号类型、句长分组比较三个模型的错误率，发现混合表情样本贡献了 SVM 55 个错误中的 53 个；TextCNN 在超过 40 个 token 的长文本上错误率升至 18.18%，定位了截断策略的局限。

### 测试集结果（2,000 条，随机种子 42）

| 模型 | 准确率 | 精确率(宏) | 召回率(宏) | F1(宏) |
|---|---|---|---|---|
| TF-IDF + 多项式朴素贝叶斯 | 0.8850 | 0.8855 | 0.8850 | 0.8850 |
| TF-IDF + 线性 SVM | **0.9725** | **0.9726** | **0.9725** | **0.9725** |
| TextCNN | 0.9650 | 0.9650 | 0.9650 | 0.9650 |

> TextCNN 最优验证宏 F1 为 0.9605（第 4 个 epoch），CPU 训练 5 轮共约 13 秒。
>
> TextCNN 略低于线性 SVM 的原因：本数据集的判别信号高度集中在表情/关键词等局部词级特征上，词袋线性模型已接近上限；TextCNN 使用随机初始化词嵌入、仅训练 5 轮，且测试集长文本被截断到 40 个 token（详见误差分析）。

### 表情处理消融实验（同批 20,000 样本、同 8:1:1 划分）

| 表情处理方式 | 线性 SVM 准确率 | 朴素贝叶斯准确率 |
|---|---|---|
| 删除方括号表情（常规做法） | 0.6770 | 0.7190 |
| **保留为词 token（本项目）** | **0.9760** | **0.8685** |

### 仅表情词特征对照（同一划分）

| 特征 | 候选表情词 | TF-IDF 维度 | 测试集准确率 | 宏 F1 |
|---|---|---|---|---|
| 仅由方括号表情转换得到的 token | 170 | 126 | **0.9800** | **0.9800** |

> 结论：在该数据集上"只见表情、不看正文"即可达到 98% 准确率，提示数据集标签与表情强绑定。模型取得的高分并不能完全等同于真实语境理解能力，报告第 7.4、9 章对这一局限做了讨论。

---

## 2. 环境依赖与安装

- **操作系统**：Windows 11
- **Python**：3.11.18（conda 环境名 `nlp_sentiment`）
- **硬件**：NVIDIA RTX 5060 Laptop 8GB；本项目使用 **PyTorch 2.16.0 CPU 版** 即可完整复现（约 13 秒完成 TextCNN 5 轮训练）。如有可用 CUDA 环境，安装对应 CUDA 版 torch 会自动加速，无需修改代码。

```bash
conda create -n nlp_sentiment python=3.11 -y
conda activate nlp_sentiment
pip install -r requirements.txt
```

依赖见 [requirements.txt](requirements.txt)：`torch`、`numpy`、`pandas`、`scikit-learn`、`scipy`、`jieba`、`matplotlib`、`wordcloud`、`tqdm`。

> 若安装 `torch==2.16.0` 时默认源速度慢，可使用 CPU 源：
> `pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu`

---

## 3. 数据准备

数据集来自开源中文语料库 [SophonPlus/ChineseNlpCorpus](https://github.com/SophonPlus/ChineseNlpCorpus) 中的 `weibo_senti_100k`：119,988 条带情感标签的新浪微博，字段为 `label`（1=正面，0=负面）与 `review`（微博文本），正负样本基本均衡。

将 `weibo_senti_100k.csv` 放置到：

```
data/raw/weibo_senti_100k.csv
```

本仓库已随附该原始数据副本与预处理产物（`data/processed/`），可直接从第 2 步开始运行；如需从零复现全部流程，按下列顺序执行即可。

---

## 4. 运行教程

在项目根目录（`config.py` 所在目录）依次执行：

```bash
# 1. 数据预处理：清洗 -> 分层抽样 20,000 -> jieba 分词去停用词 -> 建词表 -> 8:1:1 划分（约 1 分钟）
python src/data_preprocess.py

# 2. 基线模型：TF-IDF + 线性 SVM / 多项式朴素贝叶斯（数秒）
python src/models/baseline.py

# 3. 训练 TextCNN：5 个 epoch，按验证集宏 F1 保存最优模型（CPU 约 13 秒）
python src/train.py

# 4. 测试集评估：指标、混淆矩阵、逐条预测 predictions.csv
python src/evaluate.py

# 5. 表情与标签相关性分析 + 仅表情词特征对照（约 30 秒）
python src/analyze_emoticons.py

# 6. 观点挖掘：高频观点词词云 + 对数优势比特征观点词
python src/opinion_mining.py

# 7. 误差分析：分表情信号 / 分句长错误率 + 误判样例
python src/error_analysis.py

# 8. 可视化：分布图、句长图、训练曲线、模型对比、消融图（含词云）
python src/visualize.py

# 9. 示意图：系统总体架构图、TextCNN 结构图
python src/draw_diagrams.py

# 10.（可选，约 1 分钟）表情处理消融实验：同批样本对比 删除 / 保留 表情
python src/ablation_emoticon.py
```

> 建议顺序：先 1→2→3→4，再执行 5~9；`visualize.py` 与 `error_analysis.py` 依赖前面生成的指标与预测文件。
>
> 所有随机过程固定种子 `42`；由于 PyTorch 在 CPU/GPU 上的浮点实现差异，重新训练可能出现 ±0.5% 以内的指标波动，属正常现象。

---

## 5. 项目目录结构

```
weibo-sentiment-analysis/
├── config.py                      # 统一配置：路径、随机种子、抽样数、划分比例、模型与训练超参数
├── requirements.txt               # 依赖清单
├── README.md                      # 项目说明（本文件）
├── data/
│   ├── raw/
│   │   └── weibo_senti_100k.csv   # 原始数据（119,988 条）
│   └── processed/                 # 预处理产物
│       ├── train.csv / val.csv / test.csv
│       ├── vocab.json             # 词表（<PAD>=0, <UNK>=1, 共 18,814 词）
│       └── preprocess_stats.json  # 划分、句长、UNK 率等统计
├── src/
│   ├── data_preprocess.py         # 正则清洗、表情保留、jieba 分词、建词表、分层划分
│   ├── dataset.py                 # Dataset / DataLoader（id 化、截断补齐）
│   ├── stopwords.txt              # 409 词自定义停用词表（保留否定词与程度副词）
│   ├── models/
│   │   ├── baseline.py            # TF-IDF + LinearSVC / MultinomialNB，保存预测结果
│   │   └── textcnn.py             # TextCNN 模型定义
│   ├── train.py                   # TextCNN 训练与验证，保存最优模型与训练历史
│   ├── evaluate.py               # 指标计算、混淆矩阵、预测样例导出
│   ├── ablation_emoticon.py       # 表情删除 vs 保留 消融实验
│   ├── analyze_emoticons.py       # 表情-标签相关性统计 + 表情词对照实验
│   ├── opinion_mining.py          # 对数优势比观点词挖掘
│   ├── error_analysis.py          # 分组误差分析、误判样例
│   ├── visualize.py               # 数据分布、训练曲线、词云、对比图、消融图
│   └── draw_diagrams.py           # 系统架构图、TextCNN 结构图
└── results/
    ├── baseline_metrics.json / textcnn_metrics.json / train_history.json
    ├── ablation_emoticon.json / emoticon_stats.json / emoticon_only_metrics.json
    ├── opinion_words.json / error_analysis.json
    ├── predictions.csv / predictions_svm.csv / predictions_naive_bayes.csv
    ├── misclassified_examples.csv
    ├── textcnn_best.pt            # 最优模型权重（约 10 MB）
    └── *.png                      # 全部图表（见下节）
```

---

## 6. 实验结果样例

### 6.1 自动生成的图表（`results/`）

| 文件 | 内容 |
|---|---|
| `architecture.png` | 系统总体架构图 |
| `textcnn_architecture.png` | TextCNN 模型结构图 |
| `label_distribution.png` | 抽样数据情感分布与 8:1:1 划分 |
| `token_len_hist.png` | 训练集句长分布（`MAX_LEN=40` 覆盖 91.2% 样本） |
| `training_curves.png` | TextCNN 训练损失与验证准确率/宏 F1 曲线 |
| `model_comparison.png` | 三个模型四项指标对比 |
| `confusion_matrix_svm.png` / `confusion_matrix_naive_bayes.png` / `confusion_matrix_textcnn.png` | 各模型测试集混淆矩阵 |
| `ablation_emoticon.png` | 表情删除 / 保留消融实验柱状图 |
| `emoticon_polarity.png` | Top18 高频表情的正负向标签占比 |
| `opinion_logodds.png` | 对数优势比正/负向观点词 Top15 |
| `opinion_words_bar.png` | 正/负面高频词 Top15 条形图 |
| `wordcloud_pos.png` / `wordcloud_neg.png` | 正/负面高频词词云 |
| `error_analysis.png` | 分表情信号、分句长的错误率与置信度分布 |

### 6.2 预测样例（`predictions.csv` 节选，文本为清洗后形式）

| 文本（节选） | 真实标签 | 预测标签 | 正面概率 |
|---|---|---|---|
| 5年贡献奖没赶上，等我满10年的时候可能又取消10年贡献奖了！ 抓狂 | 0 | 0 | 0.0000 |
| 回复 :刚收到，谢谢 // :我这边没寄，我和Sandy联系一下，看谁寄过去比较方便。 // : 哈哈 | 1 | 1 | 0.9334 |
| 回复 :那直接撂倒！ 偷笑 哈哈 哈哈 酷 // :回复 : 耶 2两~ // : 泪 太帅了~这是装酒的 不是装水的~ | 1 | 0 | 0.1994 |

第三条为误判样例：转发链中混合了正负表情信号（偷笑/哈哈 与 泪），属于标签噪声与语境歧义的典型情况。

### 6.3 误差分析要点

- 测试集中 **399 条（19.95%）** 同时包含正向与负向表情。SVM 的 55 个错误中有 **53 个**、TextCNN 的 70 个错误中有 **46 个** 来自该组，错误率分别为 13.28% 与 11.53%。
- TextCNN 对长文本敏感：句长 `>40` token 的 176 条样本错误率 **18.18%**（32 条错误），而 SVM 在同一组仅 2.84%——因为 TF-IDF 基线使用完整词序列，TextCNN 被截断到 40 个 token。
- TextCNN 对正确预测的平均置信度为 0.981，错误预测为 0.776；22 个错误样本置信度仍高于 0.90，说明模型存在过度自信。

---

## 7. 可复现性说明

- 随机种子统一为 `42`（`random` / `numpy` / `torch` / 数据划分 / 模型初始化）；
- 训练集、验证集、测试集严格分层且互不重叠；词表仅使用训练集构建（`min_freq=2`，上限 20,000），避免验证/测试集信息泄漏；
- 三个模型在**完全相同的测试集**上评估；TextCNN 仅按验证集宏 F1 选择最优 epoch，测试集只用于最终报告；
- 消融实验在**同一批 20,000 条样本、同一次 8:1:1 划分**上比较，仅改变表情处理方式；
- 所有指标均由脚本写入 `results/*.json`，报告中的数字与仓库结果一一对应。

---

## 8. 分工说明

| 成员 | 分工 |
|---|---|
| 组员| 数据预处理（清洗 / 分词 / 词表 / 划分）、需求分析与总体设计、报告整合、仓库上传 |
| 组长 | 基线模型、TextCNN 实现与训练、三模型对比、训练曲线 / 混淆矩阵 / 预测样例图 |

---

## 9. 数据来源与引用

- 数据集：SophonPlus/ChineseNlpCorpus，`weibo_senti_100k`，<https://github.com/SophonPlus/ChineseNlpCorpus>
- 模型参考：Kim Y. Convolutional Neural Networks for Sentence Classification. EMNLP 2014.
- 本仓库代码为课程作业原创实现，参考公开论文思路，未直接搬运任何开源项目代码。




写在最后

如果老师看到这里，我们小组想问候您一句早上好（或者是下午好、晚上好？）
这是我们两人小组边学边做完成的大作业，里面很多东西都是边查边试才跑通的。这个选题是我挑的，因为最初我觉得这个方向很有意思，我自己有时也会看微博那些充满情绪的评论。虽然后来我发现GitHub 上已有不少类似项目，数据也比我们的更新，但亲手下载数据、写 py 文件、看着训练结果一点点出来，感觉仍然很棒。这也是我第一次在 GitHub 上公开自己的代码，粗糙之处望老师海涵，感谢您这一学期的课 :)
