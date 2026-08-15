"""批量 tokenize 单元测试 —— Day3 Step 3。

覆盖：
1. tokenize_batch 单进程模式（num_workers=1）等价于 BPETokenizer.encode
2. tokenize_batch 多进程模式保持输入顺序
3. sum_token_counts 正确累加
4. count_tokens_batch 产出 (idx, count) 元组
5. num_workers=0 / 负数应抛 ValueError
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.data.tokenize_batch import (
    count_tokens_batch,
    sum_token_counts,
    tokenize_batch,
)
from src.tokenizer import BPETokenizer


# ---------- Fixtures ----------


CORPUS = (
    "The quick brown fox jumps over the lazy dog. "
    "Hello world! SELECT * FROM users WHERE age > 18. "
    "今天是星期三，天气晴朗。"
) * 50


@pytest.fixture
def tokenizer_path(tmp_path: Path) -> str:
    """训练小 tokenizer 并 save。"""
    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text(CORPUS, encoding="utf-8")
    save_path = tmp_path / "tokenizer.json"
    tok = BPETokenizer()
    tok.train(str(corpus_path), vocab_size=500, verbose=False)
    tok.save(save_path)
    return str(save_path)


@pytest.fixture
def sample_texts() -> list[str]:
    return [
        "Hello world!",
        "The quick brown fox.",
        "今天天气晴朗适合散步",
        "SELECT * FROM users;",
        "Multi-process test sentence.",
    ] * 20  # 100 条


# ---------- 单进程测试 ----------


def test_tokenize_batch_single_process_matches_direct(tokenizer_path: str):
    """num_workers=1 输出应与 BPETokenizer.encode 完全一致。"""
    text = "Hello world today"
    tok = BPETokenizer()
    tok.load(tokenizer_path)
    expected = tok.encode(text)

    results = list(tokenize_batch([text], tokenizer_path, num_workers=1))
    assert results == [expected]


def test_tokenize_batch_single_process_multiple(tokenizer_path: str):
    """单进程处理多条文本。"""
    texts = ["Hello", "world", "today"]
    results = list(tokenize_batch(texts, tokenizer_path, num_workers=1))
    assert len(results) == 3
    assert all(isinstance(ids, list) for ids in results)
    assert all(isinstance(i, int) for ids in results for i in ids)


# ---------- 多进程测试 ----------


def test_tokenize_batch_multiprocess_preserves_order(tokenizer_path: str, sample_texts):
    """多进程 tokenize 应保持输入顺序（imap 而非 imap_unordered）。"""
    results = list(tokenize_batch(sample_texts, tokenizer_path, num_workers=2, chunksize=8))
    assert len(results) == len(sample_texts)

    # 与单进程结果对比
    single = list(tokenize_batch(sample_texts, tokenizer_path, num_workers=1))
    assert results == single


def test_tokenize_batch_multiprocess_empty_input(tokenizer_path: str):
    """空输入应产出空列表。"""
    results = list(tokenize_batch([], tokenizer_path, num_workers=2))
    assert results == []


def test_tokenize_batch_multiprocess_chinese(tokenizer_path: str):
    """中文混合文本应正确 tokenize。"""
    texts = [
        "今天天气晴朗",
        "适合外出散步",
        "带上雨伞以防万一",
    ] * 10  # 30 条
    results = list(tokenize_batch(texts, tokenizer_path, num_workers=2, chunksize=4))
    assert len(results) == 30
    # 每条至少 1 个 token
    assert all(len(ids) >= 1 for ids in results)


# ---------- Generator 输入测试 ----------


def test_tokenize_batch_accepts_generator(tokenizer_path: str):
    """texts 可以是 generator。"""
    def gen():
        for s in ["hello", "world", "test"]:
            yield s

    results = list(tokenize_batch(gen(), tokenizer_path, num_workers=1))
    assert len(results) == 3


# ---------- sum_token_counts 测试 ----------


def test_sum_token_counts_single(tokenizer_path: str, sample_texts):
    """sum_token_counts 单进程应正确累加。"""
    total = sum_token_counts(sample_texts, tokenizer_path, num_workers=1)
    # 至少每条 1 个 token（sample_texts 都是有效文本）
    assert total >= len(sample_texts)


def test_sum_token_counts_matches_sum_of_individual(tokenizer_path: str, sample_texts):
    """sum_token_counts 与逐条累加应一致。"""
    total = sum_token_counts(sample_texts, tokenizer_path, num_workers=1)

    tok = BPETokenizer()
    tok.load(tokenizer_path)
    manual_total = sum(len(tok.encode(t)) for t in sample_texts)
    assert total == manual_total


def test_sum_token_counts_multiprocess(tokenizer_path: str, sample_texts):
    """多进程 sum 应与单进程 sum 一致。"""
    single = sum_token_counts(sample_texts, tokenizer_path, num_workers=1)
    multi = sum_token_counts(sample_texts, tokenizer_path, num_workers=2)
    assert single == multi


# ---------- count_tokens_batch 测试 ----------


def test_count_tokens_batch_yields_idx_count(tokenizer_path: str, sample_texts):
    """count_tokens_batch 应产出 (idx, count) 元组。"""
    pairs = list(count_tokens_batch(sample_texts[:5], tokenizer_path, num_workers=1))
    assert len(pairs) == 5
    for idx, count in pairs:
        assert isinstance(idx, int)
        assert isinstance(count, int)
        assert count >= 1


def test_count_tokens_batch_indices_are_sequential(tokenizer_path: str, sample_texts):
    """idx 应从 0 开始递增。"""
    pairs = list(count_tokens_batch(sample_texts, tokenizer_path, num_workers=1))
    for i, (idx, _) in enumerate(pairs):
        assert idx == i


def test_count_tokens_batch_progress_callback(tokenizer_path: str, sample_texts):
    """progress_callback 应每 1000 条触发一次。"""
    calls: list[tuple[int, int]] = []
    cb = lambda idx, cum: calls.append((idx, cum))

    list(count_tokens_batch(sample_texts, tokenizer_path, num_workers=1, progress_callback=cb))
    # sample_texts = 100 条，未达 1000 阈值，不触发回调
    assert calls == []


def test_count_tokens_batch_progress_callback_triggers_at_1000(tokenizer_path: str):
    """>1000 条时回调应触发一次。"""
    # 用 generator 避免 1000 个具体字符串硬编码
    def gen():
        for i in range(1500):
            yield f"text number {i} for callback test"

    calls: list[tuple[int, int]] = []
    cb = lambda idx, cum: calls.append((idx, cum))

    list(count_tokens_batch(gen(), tokenizer_path, num_workers=1, progress_callback=cb))
    # 1500 条 / 1000 间隔 = 应触发一次（在 1000 时）
    assert len(calls) == 1
    assert calls[0] == (1000, calls[0][1])  # idx=1000, cumulative 任意正值
    assert calls[0][1] > 0


# ---------- 参数校验测试 ----------


def test_tokenize_batch_rejects_zero_workers(tokenizer_path: str):
    """num_workers=0 应抛 ValueError。"""
    with pytest.raises(ValueError, match="num_workers"):
        list(tokenize_batch(["text"], tokenizer_path, num_workers=0))


def test_tokenize_batch_rejects_negative_workers(tokenizer_path: str):
    """num_workers=-1 应抛 ValueError。"""
    with pytest.raises(ValueError, match="num_workers"):
        list(tokenize_batch(["text"], tokenizer_path, num_workers=-1))