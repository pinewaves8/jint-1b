"""自研 BPE Tokenizer 包 —— Day2 产出。

设计决策见 PLAN.md + plans/tokenizer-qwen-deepseek-kim-tokenizer-bright-spring.md。
- 算法：SentencePiece byte-level BPE（Llama 2 / Kimi K2 同路线）
- Vocab：32,000 BPE + 6 特殊 token = 32,006
- 特殊 token：endoftext / sql_start / sql_end / sql_prefix / sql_middle / sql_suffix
- 训练语料：Day3 的 FineWeb-Edu 英文子集（由调用方传入路径）
"""

from .bpe import BPETokenizer
from .special_tokens import (
    END_OF_TEXT,
    SQL_END,
    SQL_MIDDLE,
    SQL_PREFIX,
    SQL_START,
    SQL_SUFFIX,
    SPECIAL_TOKENS,
    SPECIAL_TOKENS_BY_ROLE,
)
from .fim import FIMMode, format_fim, format_fim_with_sql, split_sql

__all__ = [
    "BPETokenizer",
    "SPECIAL_TOKENS",
    "SPECIAL_TOKENS_BY_ROLE",
    "END_OF_TEXT",
    "SQL_START",
    "SQL_END",
    "SQL_PREFIX",
    "SQL_MIDDLE",
    "SQL_SUFFIX",
    "FIMMode",
    "split_sql",
    "format_fim",
    "format_fim_with_sql",
]
