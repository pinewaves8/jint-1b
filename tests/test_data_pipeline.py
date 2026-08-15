"""数据流水线单元测试 —— Day3 Step 1。

覆盖（按 plan verification 段）：
1. length_ok 边界值（min / max / 上下越界）
2. score_ok 边界值（None / 阈值 / 上下越界）
3. QualityFilter.keep_one 单条 + filter_batch 批量
4. LanguageID 模型不可用时优雅降级
5. DataSource dataclass 不可变 + 列名校验
"""

from __future__ import annotations

import pytest

from src.data.quality import (
    DEFAULT_SCORE_THRESHOLD,
    MAX_CHARS,
    MIN_CHARS,
    LanguageID,
    QualityFilter,
    length_ok,
    score_ok,
)
from src.data.sources import (
    CHINESE_FINEWEB_EDU,
    FINEWEB_EDU,
    WIKITEXT_103,
    DataSource,
    drive_raw_path,
    drive_tokenized_path,
)


# ---------- length_ok 测试 ----------


def test_length_ok_below_min():
    """< MIN_CHARS 应失败。"""
    assert length_ok("") is False
    assert length_ok("x" * (MIN_CHARS - 1)) is False


def test_length_ok_at_min():
    """== MIN_CHARS 应通过（边界包含）。"""
    assert length_ok("x" * MIN_CHARS) is True


def test_length_ok_within_range():
    """区间内应通过。"""
    assert length_ok("x" * 1000) is True


def test_length_ok_at_max():
    """== MAX_CHARS 应通过（边界包含）。"""
    assert length_ok("x" * MAX_CHARS) is True


def test_length_ok_above_max():
    """> MAX_CHARS 应失败。"""
    assert length_ok("x" * (MAX_CHARS + 1)) is False


def test_length_ok_custom_range():
    """自定义阈值应生效。"""
    assert length_ok("hello world", min_chars=5, max_chars=20) is True
    assert length_ok("hi", min_chars=5, max_chars=20) is False


# ---------- score_ok 测试 ----------


def test_score_ok_none_rejected():
    """score=None 应不通过（保守起见丢弃）。"""
    assert score_ok(None) is False


def test_score_ok_at_threshold():
    """== 阈值应通过（边界包含）。"""
    assert score_ok(3.0, threshold=3.0) is True


def test_score_ok_above_threshold():
    """> 阈值应通过。"""
    assert score_ok(4.5, threshold=3.0) is True


def test_score_ok_below_threshold():
    """< 阈值应失败。"""
    assert score_ok(2.9, threshold=3.0) is False


def test_score_ok_default_threshold():
    """未指定阈值时用 DEFAULT_SCORE_THRESHOLD=3.0。"""
    assert score_ok(3.0) is True
    assert score_ok(2.99) is False


# ---------- QualityFilter 测试 ----------


def test_filter_keep_one_passes_clean_text():
    """干净文本 + 高分应通过。"""
    qf = QualityFilter(score_threshold=3.0)
    text = "x" * 1000
    assert qf.keep_one(text, score=4.0) is True


def test_filter_keep_one_rejects_short_text():
    """短文本应失败。"""
    qf = QualityFilter(score_threshold=3.0)
    assert qf.keep_one("too short", score=5.0) is False


def test_filter_keep_one_rejects_low_score():
    """低分应失败。"""
    qf = QualityFilter(score_threshold=3.0)
    text = "x" * 1000
    assert qf.keep_one(text, score=2.5) is False


def test_filter_keep_one_rejects_long_text():
    """超长文本应失败。"""
    qf = QualityFilter(score_threshold=3.0)
    text = "x" * (MAX_CHARS + 1)
    assert qf.keep_one(text, score=5.0) is False


def test_filter_keep_one_no_score_passes_length_only():
    """score=None 时只要长度够就通过。"""
    qf = QualityFilter(score_threshold=3.0)
    text = "x" * 1000
    assert qf.keep_one(text, score=None) is True


def test_filter_batch_returns_mask_of_same_length():
    """filter_batch 应返回与输入等长的 mask。"""
    qf = QualityFilter(score_threshold=3.0)
    texts = ["x" * 500, "too short", "y" * 800]
    scores = [4.0, 5.0, 2.0]
    mask = qf.filter_batch(texts, scores)
    assert len(mask) == 3
    assert mask == [True, False, False]


def test_filter_batch_no_scores_assumes_none():
    """scores=None 时所有 score 视为 None。"""
    qf = QualityFilter(score_threshold=3.0)
    texts = ["x" * 500, "x" * 800, "too short"]
    mask = qf.filter_batch(texts, scores=None)
    # 前两个长度够但 score=None 仍通过；第三个长度不够
    assert mask == [True, True, False]


def test_filter_batch_length_mismatch_raises():
    """texts / scores 长度不一致应抛 ValueError。"""
    qf = QualityFilter(score_threshold=3.0)
    with pytest.raises(ValueError, match="length"):
        qf.filter_batch(["a", "b", "c"], scores=[1.0, 2.0])


def test_filter_batch_with_generator_input():
    """texts 可以是 generator。"""
    qf = QualityFilter(score_threshold=3.0)

    def gen():
        for s in ["x" * 500, "tiny"]:
            yield s

    mask = qf.filter_batch(gen())
    assert mask == [True, False]


# ---------- LanguageID 测试（不依赖 fasttext 模型）----------


def test_language_id_no_model_returns_none():
    """未配置 model_path 时 detect 应返回 None。"""
    lid = LanguageID(model_path=None)
    assert lid.detect("Hello world") is None


def test_language_id_no_model_is_expected_passes():
    """未配置模型时 is_expected 应通过（不阻断流水线）。"""
    lid = LanguageID(model_path=None, expected_lang="en")
    assert lid.is_expected("Hello world") is True


def test_language_id_expected_none_always_passes():
    """expected_lang=None 时 is_expected 永远通过。"""
    lid = LanguageID(expected_lang=None)
    assert lid.is_expected("anything") is True


def test_language_id_missing_model_file_returns_none(tmp_path):
    """model_path 指向不存在的文件时 detect 应返回 None（不抛异常）。"""
    lid = LanguageID(model_path=str(tmp_path / "nonexistent.bin"), expected_lang="en")
    assert lid.detect("Hello world") is None
    # is_expected 应放过（缺模型时不阻断）
    assert lid.is_expected("Hello world") is True


# ---------- DataSource 测试 ----------


def test_fineweb_edu_source_metadata():
    """FineWeb-Edu 配置应正确。"""
    assert FINEWEB_EDU.hf_path == "HuggingFaceFW/fineweb-edu"
    assert FINEWEB_EDU.hf_config == "sample-100BT"
    assert FINEWEB_EDU.text_column == "text"
    assert FINEWEB_EDU.score_column == "score"
    assert FINEWEB_EDU.expected_lang == "en"
    assert FINEWEB_EDU.default_score_threshold == 3.0
    assert FINEWEB_EDU.target_tokens == 48_000_000_000


def test_chinese_fineweb_edu_source_metadata():
    """Chinese-FineWeb-Edu V2 配置应正确。

    注意：probe 验证 hf_config 应为 None（card 没列 configs，default 即 V2）。
    之前误写为 "v2"（OpenCSG 官方文档描述有歧义，probe 结果以默认 config 为准）。
    """
    assert CHINESE_FINEWEB_EDU.hf_path == "opencsg/chinese-fineweb-edu"
    assert CHINESE_FINEWEB_EDU.hf_config is None
    assert CHINESE_FINEWEB_EDU.expected_lang == "zh"
    assert CHINESE_FINEWEB_EDU.target_tokens == 12_000_000_000


def test_wikitext_103_source_metadata():
    """WikiText-103 配置应正确（仅 val + test，不进训练）。

    注意：HF repo 是 "Salesforce/wikitext"，config 是 "wikitext-103-raw-v1"。
    之前误写为 "Salesforce/wikitext-103-v1"（HF datasets issue #795 README 描述反的）。
    """
    assert WIKITEXT_103.hf_path == "Salesforce/wikitext"
    assert WIKITEXT_103.hf_config == "wikitext-103-raw-v1"
    assert WIKITEXT_103.splits == ("validation", "test")
    assert WIKITEXT_103.score_column is None
    assert WIKITEXT_103.target_tokens == 0


def test_datasource_immutable():
    """DataSource 是 frozen dataclass。"""
    with pytest.raises(Exception):  # FrozenInstanceError
        FINEWEB_EDU.hf_path = "evil"  # type: ignore[misc]


def test_datasource_rejects_empty_hf_path():
    """空 hf_path 应抛 ValueError。"""
    with pytest.raises(ValueError, match="hf_path"):
        DataSource(
            hf_path="",
            hf_config=None,
            splits=("train",),
            text_column="text",
            score_column=None,
            expected_lang="en",
        )


def test_datasource_rejects_empty_splits():
    """空 splits 应抛 ValueError。"""
    with pytest.raises(ValueError, match="splits"):
        DataSource(
            hf_path="x/y",
            hf_config=None,
            splits=(),
            text_column="text",
            score_column=None,
            expected_lang="en",
        )


# ---------- 路径工具测试 ----------


def test_drive_raw_path_default():
    """默认 drive_root 应为 /content/drive/MyDrive/jint。"""
    path = drive_raw_path(FINEWEB_EDU)
    assert path == "/content/drive/MyDrive/jint/raw/fineweb_edu"


def test_drive_raw_path_custom_root():
    """自定义 drive_root 应生效。"""
    path = drive_raw_path(CHINESE_FINEWEB_EDU, drive_root="/tmp/jint")
    assert path == "/tmp/jint/raw/chinese_fineweb_edu"


def test_drive_tokenized_path_strips_raw_prefix():
    """tokenized 路径应去掉 raw/ 前缀（避免 raw/tokenized/raw/ 嵌套）。"""
    path = drive_tokenized_path(FINEWEB_EDU)
    assert path == "/content/drive/MyDrive/jint/tokenized/fineweb_edu/tokens.bin"


def test_drive_tokenized_path_custom_filename():
    """自定义文件名应生效。"""
    path = drive_tokenized_path(CHINESE_FINEWEB_EDU, filename="chinese_v2.bin")
    assert path == "/content/drive/MyDrive/jint/tokenized/chinese_fineweb_edu/chinese_v2.bin"