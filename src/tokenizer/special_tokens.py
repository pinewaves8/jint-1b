"""6 个特殊 token 的常量定义与匹配正则。

ID 分配（BPE 训练完成后按以下顺序追加到 vocab 末尾）：
- 32000: <|endoftext|>
- 32001: <|sql_start|>
- 32002: <|sql_end|>
- 32003: <|sql_prefix|>
- 32004: <|sql_middle|>
- 32005: <|sql_suffix|>

总 vocab = 32000 (BPE) + 6 (特殊) = 32006
"""

from __future__ import annotations

import re

# ---------- Token 字面常量 ----------

END_OF_TEXT = "<|endoftext|>"
SQL_START = "<|sql_start|>"
SQL_END = "<|sql_end|>"
SQL_PREFIX = "<|sql_prefix|>"
SQL_MIDDLE = "<|sql_middle|>"
SQL_SUFFIX = "<|sql_suffix|>"

# 完整列表（训练时按此顺序追加到 vocab 末尾）
SPECIAL_TOKENS: list[str] = [
    END_OF_TEXT,
    SQL_START,
    SQL_END,
    SQL_PREFIX,
    SQL_MIDDLE,
    SQL_SUFFIX,
]

# 角色映射（用于 FIM 工具）
SPECIAL_TOKENS_BY_ROLE: dict[str, str] = {
    "end_of_text": END_OF_TEXT,
    "sql_start": SQL_START,
    "sql_end": SQL_END,
    "prefix": SQL_PREFIX,
    "middle": SQL_MIDDLE,
    "suffix": SQL_SUFFIX,
}

# 匹配特殊 token 的正则（encode 时优先匹配，不被 BPE 拆分）
PAT = re.compile("|".join(re.escape(t) for t in SPECIAL_TOKENS))


def num_special_tokens() -> int:
    return len(SPECIAL_TOKENS)
