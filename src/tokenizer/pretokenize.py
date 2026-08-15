"""Byte-level 预分词（GPT-2 / Llama 2 / Kimi K2 同款）。

参考：
- GPT-2 paper §2.3 "Input Representation"
- Llama 2 tokenizer (SentencePiece byte-level BPE)

核心思想：
1. 把每个 byte 映射到一个 printable Unicode 字符（避免 UNK token）
2. 按 GPT-2 正则把文本切成 word
3. 每个 word 表示为 Unicode 字符元组，喂给 BPE
"""

from __future__ import annotations

import re

# ---------- byte ↔ Unicode 映射 ----------

def bytes_to_unicode() -> dict[int, str]:
    """GPT-2 风格的 byte-to-unicode 映射。

    返回 256 byte → 256 distinct printable Unicode chars 的字典。
    保证任意 UTF-8 字节序列都能被 tokenize（无 UNK）。
    """
    bs = (
        list(range(ord("!"), ord("~") + 1))      # 33-126（可见 ASCII）
        + list(range(ord("¡"), ord("¬") + 1))    # 161-172
        + list(range(ord("®"), ord("ÿ") + 1))    # 174-255（Latin-1 可打印部分）
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_BYTE_TO_UNICODE = bytes_to_unicode()
_UNICODE_TO_BYTE = {v: k for k, v in _BYTE_TO_UNICODE.items()}


def encode_bytes_to_unicode(s: str) -> str:
    """str → UTF-8 bytes → Unicode 字符串（用于 BPE vocab 存储）。"""
    return "".join(_BYTE_TO_UNICODE[b] for b in s.encode("utf-8"))


def decode_unicode_to_bytes(s: str) -> bytes:
    """Unicode 字符串 → UTF-8 bytes。"""
    return bytes(_UNICODE_TO_BYTE[c] for c in s)


# ---------- 预分词正则 ----------

# GPT-2 / Llama 2 风格。`\p{L}` / `\p{N}` 用 ASCII 近似，因为我们数据以英文为主；
# 多语言扩展时可换成 `regex` 包的 Unicode property 类。
PAT = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d"""
    r"""| ?[a-zA-Z]+"""        # 字母词（可选前导空格）
    r"""| ?[0-9]+"""            # 数字（可选前导空格）
    r"""| ?[^a-zA-Z0-9\s]+"""   # 标点串（可选前导空格）
    r"""|\s+(?!\S)"""           # 末尾空白（lookahead：后无非空白）
    r"""|\s+"""                  # 其他空白
)


def pretokenize(text: str) -> list[tuple[str, ...]]:
    """把文本切成 word 列表，每个 word 是 Unicode 字符元组。

    Args:
        text: 输入文本

    Returns:
        word 列表，例如 [("H","e","l","l","o"), (" w","o","r","l","d")]
    """
    words = []
    for token in PAT.findall(text):
        symbols = tuple(_BYTE_TO_UNICODE[b] for b in token.encode("utf-8"))
        words.append(symbols)
    return words
