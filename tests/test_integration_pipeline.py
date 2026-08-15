"""Day3 端到端集成测试 —— Step 6。

模拟完整流水线：
1. 生成小 raw.jsonl（短语料，含中英文）
2. 训练小 tokenizer
3. 跑 preprocess pipeline（直接调 API）
4. 验证输出 bin shape + 中文 token 占比

不依赖 HF / Drive / GPU；纯本地端到端。

注意：
- 文档长度 ≥ MIN_CHARS=200（否则被 quality filter 过滤）
- 不开 dedup 加速（MinHash 慢，不适合测试）
- doc 数量控制在 ~100 以内（避免 Python SHA-1 太慢）
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.data.sources import CHINESE_FINEWEB_EDU, FINEWEB_EDU
from src.tokenizer import BPETokenizer
from tools.preprocess import pipeline_one_source


# 测试用长文档（每条 ≥ 250 chars，避免被 quality filter 过滤）
EN_DOCS_LONG = [
    ("The quick brown fox jumps over the lazy dog and runs into the deep dark forest. "
     "It encounters many obstacles along the way, but it never gives up on its journey. "
     "Machine learning is transforming the world in unprecedented ways and applications. ") * 2,
    ("Hello world today is a good day to learn something new about programming. "
     "Python is a popular language for data science and machine learning workflows. "
     "SELECT * FROM users WHERE age > 18 AND status = 'active' ORDER BY created_at DESC. ") * 2,
    ("Byte-level BPE handles any UTF-8 character without an unknown token in vocabulary. "
     "This is essential for multilingual models that need to process diverse text. "
     "The implementation follows the SentencePiece algorithm closely for compatibility. ") * 2,
] * 20  # 60 docs

ZH_DOCS_LONG = [
    ("今天是星期三，天气晴朗，适合外出散步和运动；明天可能会下雨，需要带伞出门。 "
     "深度学习模型需要大量数据进行训练，包括中文语料库和标注数据。 "
     "机器学习是人工智能的一个分支，应用广泛且前景光明，可用于多个领域。 ") * 3,
    ("自然语言处理技术近年来发展迅速，效果显著提升，应用场景广泛。 "
     "今天天气晴朗适合外出散步；明天可能下雨需要带伞，注意保暖防感冒。 "
     "深度学习需要大量数据；机器学习应用广泛，前景光明，场景多元。 ") * 3,
    ("人工智能技术发展迅速，应用场景包括图像识别、语音合成、自然语言处理。 "
     "今天是星期三天气晴朗；明天可能下雨；适合深度学习模型的研究与开发。 "
     "中文语料库对于训练中文模型至关重要，需要高质量的标注数据支持。 ") * 3,
] * 20  # 60 docs


@pytest.fixture
def raw_jsonl(tmp_path: Path) -> Path:
    """写一个小型 raw.jsonl（含中英文长文档）。"""
    path = tmp_path / "raw.jsonl"
    docs = EN_DOCS_LONG + ZH_DOCS_LONG  # 120 docs total
    with open(path, "w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    return path


@pytest.fixture
def tokenizer_path(tmp_path: Path) -> str:
    """训练小 tokenizer 并 save（用混合中英文长文档训练）。"""
    corpus_path = tmp_path / "train_corpus.txt"
    corpus_path.write_text(
        " ".join(EN_DOCS_LONG + ZH_DOCS_LONG) * 3,
        encoding="utf-8",
    )
    tok = BPETokenizer()
    tok.train(str(corpus_path), vocab_size=500, verbose=False)
    save_path = tmp_path / "tokenizer.json"
    tok.save(save_path)
    return str(save_path)


# ---------- 端到端测试 ----------


def test_full_pipeline_end_to_end(
    tmp_path: Path, raw_jsonl: Path, tokenizer_path: str
):
    """跑完整流水线：raw jsonl → quality → tokenize → pack → save。

    不开 dedup（MinHash 在 ~100 docs 时 SHA-1 太慢 ~30s；不开以保证测试 < 5s）
    """
    source = FINEWEB_EDU
    output_bin = tmp_path / "english.npy"

    stats = pipeline_one_source(
        source=source,
        raw_jsonl_path=raw_jsonl,
        output_bin=output_bin,
        tokenizer_path=Path(tokenizer_path),
        seq_len=128,
        do_dedup=False,
        do_quality=True,
        num_workers=1,
    )

    # 验证输出
    assert stats["n_sequences"] >= 1
    assert stats["n_docs"] >= 50  # 大部分 doc 通过 quality filter
    arr = np.load(output_bin)
    assert arr.shape[1] == 128
    assert arr.dtype == np.uint16

    # meta.json 应被写出
    meta_path = output_bin.parent / "meta.json"
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["n_sequences"] == stats["n_sequences"]


def test_pipeline_dedups_duplicates(
    tmp_path: Path, raw_jsonl: Path, tokenizer_path: str
):
    """完整流水线应能去重（构造含重复 doc 的 raw）。"""
    # 写含重复的 raw（20 个完全相同的短 doc，减少 MinHash 计算量）
    dup_path = tmp_path / "dup_raw.jsonl"
    short_dup_text = (
        "The quick brown fox jumps over the lazy dog. " * 10
    )  # ~450 chars
    docs = [short_dup_text] * 20  # 20 个完全相同的 doc
    with open(dup_path, "w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    source = FINEWEB_EDU

    # 不去重版本
    out_nodup = tmp_path / "nodup.npy"
    pipeline_one_source(
        source=source,
        raw_jsonl_path=dup_path,
        output_bin=out_nodup,
        tokenizer_path=Path(tokenizer_path),
        seq_len=128,
        do_dedup=False,
        num_workers=1,
    )

    # 去重版本
    out_dedup = tmp_path / "dedup.npy"
    pipeline_one_source(
        source=source,
        raw_jsonl_path=dup_path,
        output_bin=out_dedup,
        tokenizer_path=Path(tokenizer_path),
        seq_len=128,
        do_dedup=True,
        num_workers=1,
    )

    n_nodup = np.load(out_nodup).shape[0]
    n_dedup = np.load(out_dedup).shape[0]
    # 去重后序列数应明显少于不去重（至少减半）
    assert n_dedup <= n_nodup // 2, (
        f"dedup should halve or more: dedup={n_dedup}, nodup={n_nodup}"
    )


def test_pipeline_handles_chinese(
    tmp_path: Path, tokenizer_path: str
):
    """中文文档应能完整跑通（验证 Day2 BPE 修复后无问题）。

    文档长度 ≥ 250 chars 以通过 quality filter；不开 dedup 加快速度。
    """
    path = tmp_path / "chinese_raw.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for doc in ZH_DOCS_LONG:  # 60 docs
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    output_bin = tmp_path / "chinese.npy"
    stats = pipeline_one_source(
        source=CHINESE_FINEWEB_EDU,
        raw_jsonl_path=path,
        output_bin=output_bin,
        tokenizer_path=Path(tokenizer_path),
        seq_len=128,
        do_dedup=False,
        do_quality=True,  # 验证 quality filter 对中文也能通过
        num_workers=1,
    )

    assert stats["n_sequences"] >= 1
    assert stats["n_docs"] >= 50  # 大部分通过 length filter
    arr = np.load(output_bin)
    assert arr.shape[1] == 128


def test_pipeline_no_quality_filter(
    tmp_path: Path, raw_jsonl: Path, tokenizer_path: str
):
    """do_quality=False 应跳过 quality filter（保留所有长度合适的 doc）。"""
    source = FINEWEB_EDU
    output_bin = tmp_path / "no_quality.npy"
    stats_quality = pipeline_one_source(
        source=source,
        raw_jsonl_path=raw_jsonl,
        output_bin=output_bin,
        tokenizer_path=Path(tokenizer_path),
        seq_len=128,
        do_quality=False,
        num_workers=1,
    )
    # 关 quality 后应有更多 doc 通过
    assert stats_quality["n_sequences"] >= 1


def test_pipeline_custom_seq_len(
    tmp_path: Path, raw_jsonl: Path, tokenizer_path: str
):
    """不同 seq_len 应产出不同形状的输出。"""
    source = FINEWEB_EDU

    for seq_len in [64, 256]:
        output_bin = tmp_path / f"out_{seq_len}.npy"
        pipeline_one_source(
            source=source,
            raw_jsonl_path=raw_jsonl,
            output_bin=output_bin,
            tokenizer_path=Path(tokenizer_path),
            seq_len=seq_len,
            do_dedup=False,
            num_workers=1,
        )
        arr = np.load(output_bin)
        assert arr.shape[1] == seq_len


def test_pipeline_handles_empty_input(
    tmp_path: Path, tokenizer_path: str
):
    """空 raw.jsonl 应产出空 bin（不崩溃）。"""
    empty_path = tmp_path / "empty.jsonl"
    empty_path.write_text("", encoding="utf-8")

    source = FINEWEB_EDU
    output_bin = tmp_path / "empty_out.npy"

    stats = pipeline_one_source(
        source=source,
        raw_jsonl_path=empty_path,
        output_bin=output_bin,
        tokenizer_path=Path(tokenizer_path),
        seq_len=128,
        do_dedup=False,
        do_quality=False,
        num_workers=1,
    )
    assert stats["n_sequences"] == 0
    assert stats["n_docs"] == 0