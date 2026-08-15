"""Tokenizer 单元测试。

覆盖（与 plan 文件 verification 段对齐）：
1. byte-to-unicode 映射
2. pretokenize 返回 word 元组
3. BPE 训练 + encode/decode 往返
4. 特殊 token 注册与不被拆分
5. FIM 三种模式切分
6. save/load 往返
7. vocab_size 正确
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from src.tokenizer import (
    BPETokenizer,
    END_OF_TEXT,
    FIMMode,
    SPECIAL_TOKENS,
    SQL_END,
    SQL_START,
    format_fim,
    format_fim_with_sql,
    split_sql,
)
from src.tokenizer.pretokenize import _BYTE_TO_UNICODE


# ---------- Fixtures ----------

CORPUS_TEXT = """
The quick brown fox jumps over the lazy dog. The quick brown fox is fast.
The quick brown fox jumps over the lazy dog. The quick brown fox is fast.
Hello world! Hello world! Hello world! Hello world!
SELECT * FROM users WHERE age > 18;
SELECT id, name, email FROM users WHERE age > 18;
SELECT * FROM orders WHERE total > 100 AND status = 'paid';
INSERT INTO users (name, email) VALUES ('Alice', 'alice@example.com');
INSERT INTO users (name, email) VALUES ('Bob', 'bob@example.com');
UPDATE users SET email = 'new@example.com' WHERE id = 1;
DELETE FROM users WHERE id = 1;
The Transformer architecture is based on self-attention.
Self-attention allows the model to weigh the importance of different parts of the input.
Byte-level BPE handles any UTF-8 character without an unknown token.
"""


@pytest.fixture
def corpus_file(tmp_path: Path) -> str:
    """写一个小语料到临时文件。"""
    p = tmp_path / "corpus.txt"
    p.write_text(CORPUS_TEXT * 5, encoding="utf-8")
    return str(p)


@pytest.fixture
def tokenizer(corpus_file: str) -> BPETokenizer:
    """训练 vocab=1000 的小 tokenizer，加快测试。"""
    tok = BPETokenizer()
    tok.train(corpus_file, vocab_size=1000, verbose=False)
    return tok


# ---------- pretokenize 测试 ----------


def test_byte_to_unicode_covers_all_256_bytes():
    """byte-to-unicode 映射应覆盖 0-255 全部 byte。"""
    assert len(_BYTE_TO_UNICODE) == 256
    for b in range(256):
        assert b in _BYTE_TO_UNICODE, f"missing byte {b}"


def test_pretokenize_returns_word_tuples():
    """pretokenize 应返回 word 元组列表，每个元组是 Unicode 字符。"""
    from src.tokenizer.pretokenize import pretokenize

    words = pretokenize("Hello world!")
    assert len(words) >= 2  # 至少 "Hello" + " world" + "!"
    assert all(isinstance(w, tuple) for w in words)
    assert all(isinstance(c, str) and len(c) == 1 for w in words for c in w)


# ---------- BPE 训练 + encode/decode 测试 ----------


def test_train_produces_encoder(tokenizer: BPETokenizer):
    """训练后 encoder 应至少有 256 个 byte token + 6 个特殊 token。

    256 byte-level token 用 byte-to-unicode 映射存储（如 byte 0x20 → 'Ġ' (U+0120)），
    与 pretokenize 的字符空间一致 —— 见 bpe.py base_vocab 初始化。
    """
    assert len(tokenizer.encoder) >= 256 + 6
    # 256 个 byte-level token 应都在
    for b in range(256):
        assert _BYTE_TO_UNICODE[b] in tokenizer.encoder


def test_encode_decode_roundtrip(tokenizer: BPETokenizer):
    """encode/decode 往返应一致。"""
    tok = tokenizer
    text = "Hello world! The quick brown fox."
    ids = tok.encode(text)
    decoded = tok.decode(ids)
    assert decoded == text


def test_encode_empty_returns_empty(tokenizer: BPETokenizer):
    """空字符串应编码为空列表。"""
    assert tokenizer.encode("") == []


def test_decode_empty_returns_empty(tokenizer: BPETokenizer):
    """空列表应解码为空字符串。"""
    assert tokenizer.decode([]) == ""


def test_encode_handles_sql_keywords(tokenizer: BPETokenizer):
    """SQL 关键字应被 BPE 合理切分（不要求每关键字单 token，但不应爆炸性拆分）。"""
    tok = tokenizer
    sql = "SELECT * FROM users WHERE age > 18"
    ids = tok.encode(sql)
    # SQL 不应被拆成几百个 token（说明 BPE 合并正常）
    assert len(ids) < len(sql), "BPE 应合并字符，否则训练失败"
    # 往返一致
    assert tok.decode(ids) == sql


# ---------- 特殊 token 测试 ----------


def test_all_six_special_tokens_registered(tokenizer: BPETokenizer):
    """所有 6 个特殊 token 应被注册且 ID 唯一。"""
    tok = tokenizer
    assert len(tok.special_tokens) == 6
    ids = list(tok.special_to_id.values())
    assert len(set(ids)) == 6, "特殊 token ID 应唯一"
    for tok_str in SPECIAL_TOKENS:
        assert tok_str in tok.special_to_id


def test_vocab_size_reaches_at_least_minimum(tokenizer: BPETokenizer):
    """vocab_size 应至少 = 256 byte tokens + 6 特殊 token = 262。

    注：小语料训练可能 stop early（无更多可合并的 pair），不一定达到 vocab_size=1000。
    实际 FineWeb-Edu 1GB 训练时一定会达到 32000。与 Llama 2 参考实现行为一致。
    """
    assert tokenizer.vocab_size >= 256 + 6
    # 同时验证特殊 token 全在
    assert all(t in tokenizer.special_to_id for t in SPECIAL_TOKENS)


def test_special_tokens_not_split_during_encode(tokenizer: BPETokenizer):
    """特殊 token 应作为整体 token 出现，不被 BPE 拆分。"""
    tok = tokenizer
    text = f"{SQL_START}SELECT 1;{SQL_END}"
    ids = tok.encode(text)
    sql_start_id = tok.special_to_id[SQL_START]
    sql_end_id = tok.special_to_id[SQL_END]
    assert sql_start_id in ids
    assert sql_end_id in ids
    assert ids[0] == sql_start_id, "sql_start 应是第一个 token"
    assert ids[-1] == sql_end_id, "sql_end 应是最后一个 token"


def test_encode_with_only_special_token(tokenizer: BPETokenizer):
    """纯特殊 token 文本应只产生单个 ID。"""
    tok = tokenizer
    ids = tok.encode(END_OF_TEXT)
    assert ids == [tok.special_to_id[END_OF_TEXT]]


def test_decode_roundtrip_with_specials(tokenizer: BPETokenizer):
    """含特殊 token 的文本应能完整往返。"""
    tok = tokenizer
    text = f"{SQL_START}SELECT * FROM users;{SQL_END}"
    ids = tok.encode(text)
    decoded = tok.decode(ids)
    assert decoded == text


# ---------- FIM 测试 ----------


def test_fim_split_returns_three_parts_and_mode():
    """split_sql 应返回 prefix/middle/suffix/mode 四元组，prefix+middle+suffix == 原文本。"""
    sql = "SELECT a FROM b WHERE c = 1"
    prefix, middle, suffix, mode = split_sql(sql, rng=random.Random(42))
    assert isinstance(mode, FIMMode)
    assert prefix + middle + suffix == sql


def test_fim_split_three_modes():
    """三种 mode 都能产生非空合理切分。"""
    sql = "SELECT a FROM b WHERE c = 1 AND d > 5"

    for mode in [FIMMode.PREFIX, FIMMode.SUFFIX, FIMMode.MIDDLE]:
        prefix, middle, suffix, ret_mode = split_sql(sql, mode=mode, rng=random.Random(42))
        assert ret_mode == mode
        assert prefix + middle + suffix == sql
        # 至少有一段非空
        assert prefix or middle or suffix


def test_fim_format_includes_all_three_special_tokens(tokenizer: BPETokenizer):
    """format_fim 输出应包含 prefix / middle / suffix 三个特殊 token。"""
    prefix, middle, suffix, mode = split_sql(
        "SELECT * FROM users WHERE age > 18", rng=random.Random(0)
    )
    text = format_fim(prefix, middle, suffix, mode)
    assert "<|sql_prefix|>" in text
    assert "<|sql_middle|>" in text
    assert "<|sql_suffix|>" in text


def test_fim_format_with_sql_reconstructs_sql():
    """format_fim_with_sql 去掉特殊 token 后应还原 schema + sql（回归：双重切分错位）。"""
    from src.tokenizer.special_tokens import SPECIAL_TOKENS_BY_ROLE

    schema = "Table users(id, name, email)\n"
    sql = "SELECT id FROM users WHERE age > 18 GROUP BY id"
    sp = SPECIAL_TOKENS_BY_ROLE

    def segment_after(text: str, tok: str) -> str:
        # 取 tok 之后到下一个特殊 token 之间的文本（顺序无关，兼容 SUFFIX 模式）
        after = text.split(tok, 1)[1]
        for other in (sp["prefix"], sp["middle"], sp["suffix"]):
            after = after.split(other, 1)[0]
        return after

    for seed in range(10):
        text = format_fim_with_sql(schema, sql, rng=random.Random(seed))
        prefix_part = segment_after(text, sp["prefix"])
        middle = segment_after(text, sp["middle"])
        suffix = segment_after(text, sp["suffix"])
        assert prefix_part + middle + suffix == schema + sql, (
            f"seed={seed} reconstruct failed:\n{prefix_part + middle + suffix!r}\nvs\n{schema + sql!r}"
        )


def test_fim_format_with_sql_includes_schema(tokenizer: BPETokenizer):
    """format_fim_with_sql 应把 schema 接到 prefix。"""
    schema = "Table users(id, name, email)\n"
    sql = "SELECT id FROM users"
    text = format_fim_with_sql(schema, sql, rng=random.Random(0))
    assert schema in text
    # schema 出现在 prefix 部分（在 <|sql_middle|> 之前）
    assert text.index(schema) < text.index("<|sql_middle|>")


# ---------- 持久化测试 ----------


def test_save_load_roundtrip(tokenizer: BPETokenizer, tmp_path: Path):
    """save/load 应保留 encoder / bpe_ranks / special_tokens，encode 结果一致。"""
    tok = tokenizer
    save_path = tmp_path / "tokenizer.json"
    tok.save(save_path)

    tok2 = BPETokenizer()
    tok2.load(save_path)

    assert tok2.vocab_size == tok.vocab_size
    assert tok2.special_to_id == tok.special_to_id

    for text in [
        "Hello world!",
        f"{SQL_START}SELECT 1;{SQL_END}",
        END_OF_TEXT,
    ]:
        assert tok.encode(text) == tok2.encode(text)
        assert tok.decode(tok.encode(text)) == tok2.decode(tok2.encode(text))
