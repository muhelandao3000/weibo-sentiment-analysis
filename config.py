"""
项目统一配置：路径、随机种子、数据划分与模型超参数。
所有脚本都从这里读取配置，避免在多个文件里写死数字。
"""
from pathlib import Path

# 项目根目录（本文件所在目录）
BASE_DIR = Path(__file__).resolve().parent

# 数据路径
RAW_DATA = BASE_DIR / "data" / "raw" / "weibo_senti_100k.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"

# 随机种子：固定后训练结果可复现
RANDOM_SEED = 42

# 从全量 119988 条中分层抽样的样本总数（正负各一半，保持类别均衡）
SAMPLE_SIZE = 20000

# 停用词表路径
STOPWORDS_FILE = BASE_DIR / "src" / "stopwords.txt"

# 数据集划分比例：训练 / 验证 / 测试
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

# 文本与词表超参数
MAX_VOCAB_SIZE = 20000   # 词表最大容量
MIN_FREQ = 2             # 词的最低出现次数，低于该值丢弃
MAX_LEN = 40             # 句子统一截断/补齐到的长度

# 训练超参数（TextCNN）
BATCH_SIZE = 128
EPOCHS = 5
LEARNING_RATE = 1e-3
EMBEDDING_DIM = 128
NUM_FILTERS = 128        # 卷积核数量
KERNEL_SIZES = (2, 3, 4)  # 多尺度卷积核
DROPOUT = 0.5
NUM_CLASSES = 2

# 确保输出目录存在
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
