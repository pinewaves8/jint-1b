"""MinHash dedup 单元测试 —— Day3 Step 2。

覆盖：
1. text_to_shingles 边界 + 中文支持
2. MinHasher.signature 同文本 → 同签名
3. estimate_jaccard 与 exact_jaccard 一致性
4. MinHashLSH.band_hashes 输出 shape
5. Deduper.is_unique 同文本 / 近似文本 / 不相关文本 行为
6. dedup_stream 便利函数
"""

from __future__ import annotations

import numpy as np
import pytest

from src.data.dedup import (
    DEFAULT_BANDS,
    DEFAULT_NGRAM,
    DEFAULT_NUM_PERM,
    DEFAULT_ROWS,
    Deduper,
    MinHasher,
    MinHashLSH,
    dedup_stream,
    estimate_jaccard,
    exact_jaccard,
    text_to_shingles,
)


# ---------- text_to_shingles 测试 ----------


def test_shingles_short_text_returns_single():
    """长度 < ngram 时返回单个 shingle。"""
    shingles = text_to_shingles("abc", ngram=5)
    assert shingles == {"abc"}


def test_shingles_exact_length_returns_one():
    """长度 == ngram 时返回一个 shingle。"""
    shingles = text_to_shingles("abcde", ngram=5)
    assert shingles == {"abcde"}


def test_shingles_longer_text_returns_multiple():
    """长度 > ngram 时返回 len-ngram+1 个 shingles。"""
    shingles = text_to_shingles("abcdefgh", ngram=5)
    assert shingles == {"abcde", "bcdef", "cdefg", "defgh"}


def test_shingles_dedup_repeated_grams():
    """重复 ngram 应去重（返回 set）。"""
    shingles = text_to_shingles("aaaaa", ngram=3)  # "aaa" 重复
    assert shingles == {"aaa"}


def test_shingles_chinese():
    """中文字符应正确切片（按 Unicode 码点）。"""
    shingles = text_to_shingles("你好世界欢迎", ngram=2)
    assert shingles == {"你好", "好世", "世界", "界欢", "欢迎"}


def test_shingles_default_ngram_is_5():
    """默认 ngram 应为 5。"""
    assert DEFAULT_NGRAM == 5


# ---------- MinHasher 测试 ----------


def test_hasher_signature_shape():
    """签名 shape 应为 (num_perm,)。"""
    hasher = MinHasher(num_perm=128)
    sig = hasher.signature({"hello", "world"})
    assert sig.shape == (128,)
    assert sig.dtype == "uint32"


def test_hasher_empty_shingles_returns_max():
    """空 shingle 集应返回全 uint32 max（极端情况）。"""
    hasher = MinHasher(num_perm=128)
    sig = hasher.signature(set())
    assert (sig == 2**32 - 1).all()


def test_hasher_same_text_same_signature():
    """相同文本应产生相同签名。"""
    hasher = MinHasher(num_perm=128)
    text = "The quick brown fox jumps over the lazy dog"
    s1 = hasher.signature(text_to_shingles(text))
    s2 = hasher.signature(text_to_shingles(text))
    assert (s1 == s2).all()


def test_hasher_different_perm_different_signature():
    """不同 perm 数应得到不同签名长度。"""
    h64 = MinHasher(num_perm=64)
    h128 = MinHasher(num_perm=128)
    text = "some sample text for hashing"
    sig64 = h64.signature(text_to_shingles(text))
    sig128 = h128.signature(text_to_shingles(text))
    assert sig64.shape == (64,)
    assert sig128.shape == (128,)


# ---------- estimate_jaccard vs exact_jaccard 测试 ----------


def test_jaccard_identical_texts():
    """相同文本 Jaccard = 1.0。"""
    text = "The quick brown fox jumps over the lazy dog"
    sh = text_to_shingles(text)
    assert exact_jaccard(sh, sh) == 1.0


def test_jaccard_disjoint_texts():
    """完全不重叠文本 Jaccard = 0.0。"""
    s1 = text_to_shingles("abcdefgh")
    s2 = text_to_shingles("ijklmnop")
    assert exact_jaccard(s1, s2) == 0.0


def test_jaccard_both_empty():
    """两个空集 Jaccard = 1.0（约定）。"""
    assert exact_jaccard(set(), set()) == 1.0


def test_jaccard_one_empty():
    """一边空集 Jaccard = 0.0。"""
    assert exact_jaccard({"a"}, set()) == 0.0


def test_estimate_jaccard_close_to_exact_for_high_overlap():
    """MinHash 估算的高重叠文档应接近精确值。"""
    text1 = "the quick brown fox jumps over the lazy dog and runs away"
    text2 = "the quick brown fox jumps over the lazy dog and sleeps there"
    sh1 = text_to_shingles(text1)
    sh2 = text_to_shingles(text2)
    exact = exact_jaccard(sh1, sh2)
    hasher = MinHasher(num_perm=128)
    sig1 = hasher.signature(sh1)
    sig2 = hasher.signature(sh2)
    est = estimate_jaccard(sig1, sig2)
    # 128 perm 误差 < 0.1（标准差 ≈ sqrt(0.5*0.5/128) ≈ 0.044）
    assert abs(est - exact) < 0.15


def test_estimate_jaccard_shape_mismatch_raises():
    """不同长度签名应抛 ValueError。"""
    s1 = np.zeros(64, dtype="uint32")
    s2 = np.zeros(128, dtype="uint32")
    with pytest.raises(ValueError, match="shape"):
        estimate_jaccard(s1, s2)


# ---------- MinHashLSH 测试 ----------


def test_lsh_init_validates_bands_times_rows():
    """bands × rows 必须 == num_perm。"""
    with pytest.raises(ValueError, match="bands × rows"):
        MinHashLSH(threshold=0.7, num_perm=128, bands=10, rows=10)  # 100 != 128


def test_lsh_default_params_match():
    """默认 bands=16, rows=8, num_perm=128 应通过校验（16 × 8 = 128）。"""
    lsh = MinHashLSH()
    assert lsh.bands == DEFAULT_BANDS
    assert lsh.rows == DEFAULT_ROWS
    assert lsh.bands * lsh.rows == lsh.num_perm == DEFAULT_NUM_PERM


def test_lsh_band_hashes_length():
    """band_hashes 应返回 bands 个 int。"""
    lsh = MinHashLSH(num_perm=128, bands=16, rows=8)
    hasher = MinHasher(num_perm=128)
    sig = hasher.signature(text_to_shingles("hello world test text"))
    hashes = lsh.band_hashes(sig)
    assert len(hashes) == 16
    assert all(isinstance(h, int) for h in hashes)


def test_lsh_identical_signatures_same_band_hashes():
    """相同签名应得到完全相同的 band-hash 列表。"""
    lsh = MinHashLSH(num_perm=128, bands=16, rows=8)
    hasher = MinHasher(num_perm=128)
    sig1 = hasher.signature(text_to_shingles("hello world"))
    sig2 = hasher.signature(text_to_shingles("hello world"))
    assert lsh.band_hashes(sig1) == lsh.band_hashes(sig2)


# ---------- Deduper 测试 ----------


def test_deduper_first_doc_unique():
    """第一条文档应被视为唯一。"""
    deduper = Deduper()
    assert deduper.is_unique("This is the first document in the corpus") is True
    assert deduper.n_seen == 1


def test_deduper_identical_doc_duplicate():
    """第二条完全相同的文档应被识别为重复。"""
    deduper = Deduper()
    text = "The quick brown fox jumps over the lazy dog " * 10
    assert deduper.is_unique(text) is True
    assert deduper.is_unique(text) is False
    assert deduper.n_seen == 1


def test_deduper_high_overlap_marked_duplicate():
    """高重叠文档（> threshold）应被识别为重复。"""
    deduper = Deduper(threshold=0.7)
    text1 = "The quick brown fox jumps over the lazy dog and runs into the forest at night"
    text2 = "The quick brown fox jumps over the lazy dog and runs into the forest at dusk"
    assert deduper.is_unique(text1) is True
    # text2 与 text1 高度相似（只差 "night"/"dusk"）
    assert deduper.is_unique(text2) is False
    assert deduper.n_seen == 1


def test_deduper_completely_different_unique():
    """完全不相关的文档应保留为唯一。"""
    deduper = Deduper()
    assert deduper.is_unique("hello world this is document number one") is True
    assert deduper.is_unique("Python is a programming language used for ML") is True
    assert deduper.is_unique("Today the weather is sunny and warm outside") is True
    assert deduper.n_seen == 3


def test_deduper_chinese_dedup():
    """中文文档去重应正常工作。"""
    deduper = Deduper()
    text1 = "今天是星期三，天气晴朗，适合外出散步"
    text2 = "今天是星期三，天气晴朗，适合外出散步"  # 完全相同
    text3 = "明天可能会下雨，需要带伞出门"  # 完全不相关
    assert deduper.is_unique(text1) is True
    assert deduper.is_unique(text2) is False
    assert deduper.is_unique(text3) is True
    assert deduper.n_seen == 2


def test_deduper_threshold_configurable():
    """threshold 越低 → 越容易判定重复。"""
    # 高 threshold（严格）：近似文本保留
    d_strict = Deduper(threshold=0.95)
    text1 = "Python is great for machine learning and data science applications today"
    text2 = "Python is great for machine learning and data science apps today"  # 差 "applications"
    assert d_strict.is_unique(text1) is True
    assert d_strict.is_unique(text2) is True  # 严格时保留
    # 低 threshold（宽松）：近似文本判重复
    d_loose = Deduper(threshold=0.3)
    assert d_loose.is_unique(text1) is True
    assert d_loose.is_unique(text2) is False  # 宽松时判重
    assert d_loose.n_seen == 1


# ---------- dedup_stream 测试 ----------


def test_dedup_stream_yields_only_unique():
    """dedup_stream 应只产出唯一文档。"""
    texts = [
        "Document A is about machine learning",
        "Document A is about machine learning",  # 重复
        "Document B is about cooking recipes",
        "Document A is about machine learning",  # 重复
        "Document C is about gardening",
    ]
    result = list(dedup_stream(texts))
    assert result == [
        "Document A is about machine learning",
        "Document B is about cooking recipes",
        "Document C is about gardening",
    ]


def test_dedup_stream_empty_input():
    """空输入应产出空列表。"""
    assert list(dedup_stream([])) == []


def test_dedup_stream_all_duplicates():
    """全部重复应只剩第一个。"""
    text = "Identical text repeated multiple times here"
    result = list(dedup_stream([text, text, text, text]))
    assert result == [text]