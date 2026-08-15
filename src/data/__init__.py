"""数据预处理流水线 —— Day3 产出。

模块清单（按流水线顺序）：
- sources：3 个数据源（FineWeb-Edu / Chinese-FineWeb-Edu / WikiText-103）的 HF 元信息
- quality：长度过滤 + 质量评分阈值 + fasttext 语言 ID
- dedup：MinHash LSH 去重（5-gram, 128 perm, 阈值 0.7）
- tokenize_batch：调用 Day2 BPETokenizer 做批量 tokenize，支持 multiprocessing
- packing：把 token 流打包成 8192-token 序列，序列间加 <|endoftext|>
- pipeline：主入口 —— sources → quality → dedup → tokenize → packing → save
- mixing：按比例 shuffle 英文/中文 bin 为 mixed.bin

存储约定（已决策）：
- raw parquet + tokenized bin 全落 Google Drive（mount 到 /content/drive/MyDrive/jint/）
- 训练时 np.load(..., mmap_mode='r') 零拷贝
"""

from .sources import (
    CHINESE_FINEWEB_EDU,
    FINEWEB_EDU,
    WIKITEXT_103,
    DataSource,
)
from .quality import (
    DEFAULT_SCORE_THRESHOLD,
    MAX_CHARS,
    MIN_CHARS,
    LanguageID,
    length_ok,
    score_ok,
)

__all__ = [
    "DataSource",
    "FINEWEB_EDU",
    "CHINESE_FINEWEB_EDU",
    "WIKITEXT_103",
    "MIN_CHARS",
    "MAX_CHARS",
    "DEFAULT_SCORE_THRESHOLD",
    "length_ok",
    "score_ok",
    "LanguageID",
]