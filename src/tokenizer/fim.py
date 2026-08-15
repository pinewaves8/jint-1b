"""FIM（Fill-in-Middle）数据切分工具 —— SQL 补全训练用。

切分模式（与 DeepSeek Coder / Qwen Coder 一致）：
- PREFIX 模式（50%）：保留 schema + 开头，从中间往后补全
- SUFFIX 模式（30%）：保留 schema + 结尾，从前往后补全
- MIDDLE 模式（20%）：保留头尾，中间补子查询

默认比例可在调用 split_sql 时通过 mode 参数强制指定，或不指定时按概率随机选。

典型用法（构造训练样本）：
    from src.tokenizer import (
        BPETokenizer, split_sql, format_fim_with_sql, FIMMode,
    )

    tok = BPETokenizer()
    tok.train(...)

    schema = "Table users(id, name, email)\\n"
    sql = "SELECT id, name FROM users WHERE age > 18;"

    text = format_fim_with_sql(schema, sql, rng=random.Random(42))
    ids = tok.encode(text)
"""

from __future__ import annotations

import random
from enum import Enum
from typing import Optional

from .special_tokens import SPECIAL_TOKENS_BY_ROLE


class FIMMode(str, Enum):
    PREFIX = "prefix"
    SUFFIX = "suffix"
    MIDDLE = "middle"


# 默认切分比例（与 DeepSeek Coder 一致）
DEFAULT_RATIOS = {
    FIMMode.PREFIX: 0.5,
    FIMMode.SUFFIX: 0.3,
    FIMMode.MIDDLE: 0.2,
}


def _pick_split_points(
    text: str, mode: FIMMode, rng: random.Random
) -> tuple[int, int]:
    """根据 mode 选两个切分点 (start, end)，满足 0 <= start <= end <= len(text)。

    Returns:
        (start, end) —— prefix = text[:start], middle = text[start:end], suffix = text[end:]
    """
    n = len(text)
    if n < 3:
        return 0, n

    if mode == FIMMode.PREFIX:
        # 保留 prefix（开头），补 middle + suffix
        start = 0
        end = rng.randint(max(1, n // 2), n)
    elif mode == FIMMode.SUFFIX:
        # 保留 suffix（结尾），补 prefix + middle
        start = rng.randint(0, max(1, n // 2))
        end = n
    else:  # MIDDLE
        # 保留 prefix + suffix，补 middle
        start = rng.randint(max(1, n // 4), max(2, n // 2))
        end = rng.randint(max(start + 1, n // 2), min(n, 3 * n // 4))

    # 防御：start >= end 时退化到全文
    if start >= end:
        start, end = 0, n
    return start, end


def split_sql(
    text: str,
    mode: Optional[FIMMode] = None,
    rng: Optional[random.Random] = None,
) -> tuple[str, str, str, FIMMode]:
    """把 SQL 文本切成 prefix / middle / suffix 三段。

    Args:
        text: SQL 字符串
        mode: 指定模式；None 时按默认比例（0.5/0.3/0.2）随机选
        rng: 随机数生成器（用于可复现实验）

    Returns:
        (prefix, middle, suffix, mode)
    """
    if rng is None:
        rng = random.Random()

    if mode is None:
        r = rng.random()
        # 累积概率
        cum = 0.0
        for m, p in DEFAULT_RATIOS.items():
            cum += p
            if r < cum:
                mode = m
                break
        else:
            mode = FIMMode.PREFIX

    start, end = _pick_split_points(text, mode, rng)
    return text[:start], text[start:end], text[end:], mode


def format_fim(
    prefix: str,
    middle: str,
    suffix: str,
    mode: FIMMode,
    sp_tokens: Optional[dict[str, str]] = None,
) -> str:
    """把 FIM 三段包装成训练文本。

    不同 mode 的 token 顺序：
    - PREFIX: <|sql_prefix|> prefix <|sql_middle|> middle <|sql_suffix|> suffix
    - SUFFIX: <|sql_suffix|> suffix <|sql_middle|> middle <|sql_prefix|> prefix
    - MIDDLE: <|sql_prefix|> prefix <|sql_middle|> middle <|sql_suffix|> suffix

    Args:
        prefix, middle, suffix: FIM 三段
        mode: 切分模式
        sp_tokens: 特殊 token 字典，键为角色（'prefix'/'middle'/'suffix'）；None 时用默认 SPECIAL_TOKENS_BY_ROLE

    Returns:
        包装后的字符串
    """
    if sp_tokens is None:
        sp_tokens = SPECIAL_TOKENS_BY_ROLE

    if mode == FIMMode.SUFFIX:
        # suffix 在前（要补的是 prefix + middle）
        return (
            f"{sp_tokens['suffix']}{suffix}"
            f"{sp_tokens['middle']}{middle}"
            f"{sp_tokens['prefix']}{prefix}"
        )
    # PREFIX / MIDDLE 同顺序
    return (
        f"{sp_tokens['prefix']}{prefix}"
        f"{sp_tokens['middle']}{middle}"
        f"{sp_tokens['suffix']}{suffix}"
    )


def format_fim_with_sql(
    schema: str,
    sql: str,
    sp_tokens: Optional[dict[str, str]] = None,
    rng: Optional[random.Random] = None,
) -> str:
    """便利函数：把 schema + SQL 包成 FIM 训练样本。

    schema 总是在 prefix 位置（补全时模型先看到 schema）。
    SQL 总是在 suffix 位置（要补全的目标）。
    """
    if sp_tokens is None:
        sp_tokens = SPECIAL_TOKENS_BY_ROLE

    # 只切一次，保证 prefix + middle + suffix == sql。
    # 之前调用两次 split_sql、各用独立随机切点 → middle 来自第一次、prefix/suffix
    # 来自第二次，拼接后无法还原原 SQL（FIM 训练样本静默损坏）。
    prefix_part, middle, suffix_part, mode = split_sql(sql, rng=rng)
    return format_fim(schema + prefix_part, middle, suffix_part, mode, sp_tokens)
