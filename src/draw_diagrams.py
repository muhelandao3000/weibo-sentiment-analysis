"""用 matplotlib 绘制报告所需的示意图（无需手工绘图工具，保证仓库自包含可复现）。

输出：
  results/architecture.png          系统总体架构图（数据层 → 预处理层 → 模型层 → 分析应用层）
  results/textcnn_architecture.png  TextCNN 模型结构图（多尺度卷积 + 最大池化 + 全连接）
运行: python src/draw_diagrams.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

C_BLUE = "#dbeafe"
C_BLUE_E = "#2563eb"
C_GREEN = "#dcfce7"
C_GREEN_E = "#16a34a"
C_ORANGE = "#ffedd5"
C_ORANGE_E = "#ea580c"
C_PURPLE = "#ede9fe"
C_PURPLE_E = "#7c3aed"
C_GRAY = "#f1f5f9"
C_GRAY_E = "#64748b"
TEXT = "#1e293b"


def box(ax, x, y, w, h, title, body="", fc=C_BLUE, ec=C_BLUE_E, title_size=11, body_size=9, lw=1.4):
    """以 (x, y) 为左下角绘制圆角矩形，标题加粗，正文另起一行。"""
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.025",
                           linewidth=lw, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(patch)
    if body:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=TEXT, zorder=3)
        ax.text(x + w / 2, y + h * 0.32, body, ha="center", va="center",
                fontsize=body_size, color="#334155", zorder=3, linespacing=1.45)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=TEXT, zorder=3, linespacing=1.4)
    return patch


def arrow(ax, p1, p2, color="#475569", lw=1.6, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=14,
                                 linewidth=lw, color=color, connectionstyle=f"arc3,rad={rad}",
                                 linestyle=ls, zorder=1, shrinkA=2, shrinkB=2))


def draw_architecture():
    fig, ax = plt.subplots(figsize=(12.2, 6.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.965, "社交媒体文本观点挖掘与情感倾向分析——系统总体架构",
            ha="center", va="center", fontsize=15, fontweight="bold", color=TEXT)

    # 四个分层容器
    layers = [
        (0.025, 0.70, "① 数据层", C_GRAY, C_GRAY_E),
        (0.265, 0.70, "② 预处理层", C_BLUE, C_BLUE_E),
        (0.525, 0.70, "③ 模型与评估层", C_GREEN, C_GREEN_E),
        (0.775, 0.70, "④ 分析应用层", C_ORANGE, C_ORANGE_E),
    ]
    for x, w, name, fc, ec in layers:
        ax.add_patch(FancyBboxPatch((x, 0.12), w, 0.76, boxstyle="round,pad=0.008,rounding_size=0.02",
                                    facecolor="#ffffff", edgecolor=ec, linewidth=1.2, linestyle="--", zorder=0))
        ax.text(x + 0.012, 0.905, name, ha="left", va="center", fontsize=11.5,
                fontweight="bold", color=ec)

    # 数据层
    box(ax, 0.04, 0.60, 0.195, 0.17,
        "weibo_senti_100k", "119,988 条微博\nlabel：1 正面 / 0 负面\n（正负各约 6 万条）")
    box(ax, 0.04, 0.36, 0.195, 0.17,
        "数据审查与探索", "缺失/重复检查\n字符长度、类别分布\n表情-标签相关性", fc="#e2e8f0", ec=C_GRAY_E)
    box(ax, 0.04, 0.15, 0.195, 0.15,
        "开源数据说明", "SophonPlus/\nChineseNlpCorpus", fc="#e2e8f0", ec=C_GRAY_E, title_size=10)

    # 预处理层
    box(ax, 0.28, 0.62, 0.225, 0.155,
        "正则清洗", "去 URL / @用户 / #井号\n方括号表情 → 词 token 保留")
    box(ax, 0.28, 0.43, 0.225, 0.155,
        "jieba 分词 + 停用词", "409 词自定义停用词表\n保留否定词、程度副词、数字")
    box(ax, 0.28, 0.24, 0.225, 0.155,
        "词表与数据划分", "仅训练集建词表（18,814）\n8:1:1 分层划分，seed=42")

    # 模型层
    box(ax, 0.538, 0.64, 0.212, 0.14,
        "传统机器学习基线", "TF-IDF（17,595 维）\n+ 线性 SVM / 朴素贝叶斯", fc=C_GREEN, ec=C_GREEN_E)
    box(ax, 0.538, 0.45, 0.212, 0.14,
        "深度模型 TextCNN", "嵌入 128 + 卷积核 2/3/4\n各 128 通道 + Dropout 0.5", fc=C_GREEN, ec=C_GREEN_E)
    box(ax, 0.538, 0.24, 0.212, 0.16,
        "统一评估与诊断", "准确率 / 宏 P-R-F1 / 混淆矩阵\n表情消融 · 仅表情对照 · 误差分析\n（同一测试集 2,000 条）", fc="#bbf7d0", ec=C_GREEN_E, body_size=8.2)

    # 应用层
    box(ax, 0.787, 0.62, 0.18, 0.16,
        "观点挖掘", "高频观点词统计\n正/负向词云\n对数优势比特征词", fc=C_ORANGE, ec=C_ORANGE_E)
    box(ax, 0.787, 0.43, 0.18, 0.14,
        "可视化图表", "训练曲线、模型对比\n混淆矩阵、误差分组", fc=C_ORANGE, ec=C_ORANGE_E)
    box(ax, 0.787, 0.24, 0.18, 0.14,
        "工程与复现", "统一 config.py\nREADME + requirements\n公开代码仓库", fc=C_ORANGE, ec=C_ORANGE_E, body_size=8.2)

    # 箭头：层内
    arrow(ax, (0.1375, 0.60), (0.1375, 0.53))
    arrow(ax, (0.1375, 0.36), (0.1375, 0.30))
    # 层间
    arrow(ax, (0.235, 0.685), (0.28, 0.685))
    arrow(ax, (0.505, 0.71), (0.538, 0.71))
    arrow(ax, (0.505, 0.50), (0.538, 0.50))
    arrow(ax, (0.505, 0.31), (0.538, 0.31))
    arrow(ax, (0.75, 0.70), (0.787, 0.70))
    arrow(ax, (0.66, 0.45), (0.66, 0.40))
    arrow(ax, (0.66, 0.64), (0.66, 0.59))

    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "architecture.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_textcnn():
    fig, ax = plt.subplots(figsize=(12.2, 5.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.95, "TextCNN 模型结构（多尺度卷积核 2 / 3 / 4，嵌入维度 128，每类卷积核 128 个）",
            ha="center", va="center", fontsize=14, fontweight="bold", color=TEXT)

    # 输入与嵌入
    box(ax, 0.015, 0.38, 0.13, 0.20, "输入文本", "分词 → id 序列\n长度 L = 40", fc=C_GRAY, ec=C_GRAY_E, title_size=10.5, body_size=8.8)
    box(ax, 0.175, 0.36, 0.15, 0.24, "Embedding", "18,814 × 128\npadding_idx = 0", fc=C_BLUE, ec=C_BLUE_E, title_size=10.5, body_size=8.8)
    ax.text(0.25, 0.33, "输出 (B, 40, 128)", ha="center", va="center", fontsize=8.5, color="#475569")

    # 三个卷积分支
    branch_y = [0.68, 0.44, 0.20]
    ks = [2, 3, 4]
    for y, k in zip(branch_y, ks):
        box(ax, 0.375, y, 0.165, 0.15,
            f"Conv2d  核宽 = {k}", f"128 个卷积核\n(B, 128, {40 - k + 1})", fc=C_GREEN, ec=C_GREEN_E,
            title_size=9.8, body_size=8.3)
        box(ax, 0.585, y, 0.125, 0.15,
            "ReLU + MaxPool", "时间维最大池化\n(B, 128)", fc="#bbf7d0", ec=C_GREEN_E,
            title_size=8.8, body_size=8.3)
        arrow(ax, (0.34, 0.48), (0.375, y + 0.075), rad=0.0)
        arrow(ax, (0.54, y + 0.075), (0.585, y + 0.075))
        # 卷积框内小示意：嵌入矩阵 -> 卷积核
    # 拼接
    box(ax, 0.75, 0.40, 0.105, 0.26, "Concatenate", "三路池化特征拼接\n(B, 384)", fc=C_PURPLE, ec=C_PURPLE_E, title_size=9.2, body_size=8.2)
    for y in branch_y:
        arrow(ax, (0.71, y + 0.075), (0.75, 0.53), rad=0.0)

    box(ax, 0.878, 0.46, 0.05, 0.14, "Dropout", "p = 0.5", fc=C_PURPLE, ec=C_PURPLE_E, title_size=8.4, body_size=7.8)
    box(ax, 0.878, 0.23, 0.105, 0.14, "全连接 + Softmax", "384 → 2 类\n输出正面 / 负面概率", fc=C_ORANGE, ec=C_ORANGE_E, title_size=8.8, body_size=8.0)
    arrow(ax, (0.855, 0.53), (0.878, 0.53))
    arrow(ax, (0.903, 0.46), (0.903, 0.37))

    box(ax, 0.40, 0.015, 0.56, 0.105,
        "训练配置：Adam（lr = 1e-3）· CrossEntropyLoss · batch = 128 · 5 个 epoch · 按验证集宏 F1 保存最优模型",
        fc="#f8fafc", ec="#cbd5e1", title_size=9.2)

    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "textcnn_architecture.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw_architecture()
    draw_textcnn()
    print("已生成 results/architecture.png 与 results/textcnn_architecture.png")
