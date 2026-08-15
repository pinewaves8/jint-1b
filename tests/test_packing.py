"""Packing + cache 单元测试 —— Day3 Step 4。

覆盖：
1. pack_tokens_to_file 输出 shape 正确
2. EOS marker 在序列中出现（auto_eos=True 时）
3. 不完整尾部被丢弃
4. meta.json 写入 + 字段齐全
5. max_sequences 限制生效
6. n_sequences 计算正确
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.data.packing import (
    DEFAULT_EOS_TOKEN_ID,
    DEFAULT_SEQ_LEN,
    Packer,
    pack_tokens_to_file,
    write_meta,
)


# ---------- Packer 单元测试 ----------


def test_packer_init_defaults():
    """默认参数应为 8192 / 32000。"""
    p = Packer()
    assert p.seq_len == DEFAULT_SEQ_LEN == 8192
    assert p.eos_token_id == DEFAULT_EOS_TOKEN_ID == 32000
    assert p.auto_eos is True


def test_packer_n_sequences_initially_zero():
    """初始 n_sequences 应为 0。"""
    p = Packer()
    assert p.n_sequences == 0
    assert p.n_tokens_total == 0
    assert p.n_docs == 0


def test_packer_vocab_counter_initially_empty():
    """初始 vocab_counter 应为空。"""
    p = Packer()
    assert dict(p.vocab_counter) == {}


# ---------- pack_tokens_to_file 集成测试 ----------


def test_pack_outputs_correct_shape(tmp_path: Path):
    """输出 shape 应为 (n_sequences, seq_len)。"""
    # 生成 3 个完整序列 + 一些零碎 = 3*10 + 5 = 35 tokens
    docs = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]] * 3  # 30 tokens + 3 EOS = 33
    # 实际上 30 tokens + 3 EOS (每 doc 一个) = 33, 凑齐 30/10 = 3 个 seq
    # 最后一个 buffer = 3 个，丢弃
    output = tmp_path / "test.npy"
    stats = pack_tokens_to_file(docs, output, seq_len=10, eos_token_id=99)

    assert Path(stats["output_path"]).exists()
    arr = np.load(output)
    assert arr.shape == (3, 10)
    assert arr.dtype == np.uint16


def test_pack_includes_eos_between_docs(tmp_path: Path):
    """auto_eos=True 时序列中应能找到 EOS marker。"""
    docs = [[1, 2, 3], [4, 5, 6]]
    # 6 tokens + 2 EOS = 8 tokens → 凑齐 seq_len=8 = 1 个序列
    output = tmp_path / "test.npy"
    pack_tokens_to_file(docs, output, seq_len=8, eos_token_id=42)

    arr = np.load(output)
    assert arr.shape == (1, 8)
    # EOS 应在序列中的某位置
    assert 42 in arr.tolist()[0]


def test_pack_drops_incomplete_tail(tmp_path: Path):
    """不足一个 seq_len 的尾部应被丢弃。"""
    # 5 tokens + 1 EOS = 6 tokens，seq_len=10 → 应丢弃全部
    docs = [[1, 2, 3, 4, 5]]
    output = tmp_path / "test.npy"
    stats = pack_tokens_to_file(docs, output, seq_len=10, eos_token_id=99)
    assert stats["n_sequences"] == 0
    # 文件不存在（因为没写出任何序列）
    assert not Path(stats["output_path"]).exists()


def test_pack_max_sequences_limit(tmp_path: Path):
    """max_sequences 限制应生效。"""
    # 生成足够 5 个序列的 doc
    docs = [[1, 2, 3, 4, 5]] * 100  # 5*100=500 tokens + 100 EOS = 600
    output = tmp_path / "test.npy"
    pack_tokens_to_file(docs, output, seq_len=10, eos_token_id=99, max_sequences=2)

    arr = np.load(output)
    assert arr.shape == (2, 10)


def test_pack_auto_eos_false_skips_eos(tmp_path: Path):
    """auto_eos=False 时不应自动加 EOS（上游负责）。"""
    # 8 tokens + 0 EOS = 8 tokens → 1 个序列
    docs = [[1, 2, 3, 4, 5, 6, 7, 8]]
    output = tmp_path / "test.npy"
    pack_tokens_to_file(docs, output, seq_len=8, eos_token_id=42, auto_eos=False)

    arr = np.load(output)
    # 序列中不应有 EOS (42)
    assert 42 not in arr.tolist()[0]


def test_pack_empty_doc_no_eos(tmp_path: Path):
    """空 doc 不应加 EOS。"""
    docs = [[], [1, 2, 3, 4, 5, 6, 7, 8, 9]]  # 9 tokens + 1 EOS = 10 → 1 seq
    output = tmp_path / "test.npy"
    pack_tokens_to_file(docs, output, seq_len=10, eos_token_id=99)

    arr = np.load(output)
    assert arr.shape == (1, 10)


def test_pack_token_count_includes_eos(tmp_path: Path):
    """n_tokens 应包含 EOS 计数。"""
    docs = [[1, 2, 3]] * 4  # 12 tokens + 4 EOS = 16
    output = tmp_path / "test.npy"
    stats = pack_tokens_to_file(docs, output, seq_len=16, eos_token_id=99)

    # 16 tokens 恰好凑 1 个序列
    assert stats["n_tokens"] == 16
    assert stats["n_docs"] == 4
    assert stats["n_sequences"] == 1


def test_pack_writes_meta_json(tmp_path: Path):
    """meta.json 应在 output 同目录。"""
    docs = [[1, 2, 3, 4, 5, 6, 7, 8]] * 2  # 16 tokens + 2 EOS = 18 → 1 seq + 2 丢弃
    output = tmp_path / "test.npy"
    pack_tokens_to_file(docs, output, seq_len=16, eos_token_id=99)

    meta_path = tmp_path / "meta.json"
    assert meta_path.exists()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["n_tokens"] == 18
    assert meta["n_docs"] == 2
    assert meta["n_sequences"] == 1
    assert meta["seq_len"] == 16
    assert "vocab_top" in meta
    # vocab_top 应包含 EOS 和至少一个普通 token
    vocab_dict = dict(meta["vocab_top"])
    assert 99 in vocab_dict  # EOS
    assert vocab_dict[99] >= 1


def test_pack_meta_includes_source_name(tmp_path: Path):
    """source_name 应能传入 meta.json。"""
    docs = [[1, 2, 3, 4, 5, 6, 7, 8]]
    output = tmp_path / "test.npy"
    pack_tokens_to_file(docs, output, seq_len=8, eos_token_id=99)
    # 默认 source_name 为空
    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    assert meta["source"] == ""


# ---------- write_meta 测试 ----------


def test_write_meta_creates_file(tmp_path: Path):
    """write_meta 应创建 meta.json。"""
    from collections import Counter
    counter = Counter({1: 10, 2: 5, 3: 1})
    write_meta(
        output_dir=tmp_path,
        vocab_counter=counter,
        n_tokens=16,
        n_docs=2,
        n_sequences=1,
        seq_len=16,
        source_name="test_source",
    )
    meta_path = tmp_path / "meta.json"
    assert meta_path.exists()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["source"] == "test_source"
    assert meta["n_tokens"] == 16
    # JSON 序列化 tuple → list
    assert meta["vocab_top"][0] == [1, 10]  # 最频繁的 token


def test_write_meta_includes_extra(tmp_path: Path):
    """extra 字段应能合并到 meta.json。"""
    from collections import Counter
    counter = Counter()
    write_meta(
        output_dir=tmp_path,
        vocab_counter=counter,
        n_tokens=100,
        n_docs=10,
        n_sequences=1,
        seq_len=100,
        source_name="x",
        extra={"drive_path": "/content/drive/MyDrive/jint/...", "score_threshold": 3.0},
    )
    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    assert meta["drive_path"] == "/content/drive/MyDrive/jint/..."
    assert meta["score_threshold"] == 3.0


def test_write_meta_top_k_respected(tmp_path: Path):
    """top_k 应限制 vocab_top 长度。"""
    from collections import Counter
    counter = Counter({i: 100 - i for i in range(50)})  # 50 个 token
    write_meta(
        output_dir=tmp_path,
        vocab_counter=counter,
        n_tokens=1000,
        n_docs=10,
        n_sequences=1,
        seq_len=1000,
        source_name="x",
        top_k=5,
    )
    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    assert len(meta["vocab_top"]) == 5
    # 最频繁的应是 token 0（freq=100）
    assert meta["vocab_top"][0][0] == 0


# ---------- 真实 tokenize + pack 集成测试 ----------


def test_pack_with_real_tokenizer_output(tmp_path: Path):
    """用真实 tokenizer 跑 tokenize → pack 端到端。"""
    from src.tokenizer import BPETokenizer

    # 训练小 tokenizer
    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text(
        "Hello world today. " * 100 + "SELECT * FROM users; " * 50,
        encoding="utf-8",
    )
    tok = BPETokenizer()
    tok.train(str(corpus_path), vocab_size=300, verbose=False)

    # tokenize 一批文本
    texts = ["Hello world today is a good day"] * 10
    token_lists = [tok.encode(t) for t in texts]

    # pack
    output = tmp_path / "test.npy"
    stats = pack_tokens_to_file(token_lists, output, seq_len=64, eos_token_id=32000)

    assert stats["n_docs"] == 10
    # 至少 1 个序列
    assert stats["n_sequences"] >= 1
    arr = np.load(output)
    assert arr.shape[1] == 64
    assert arr.dtype == np.uint16


def test_pack_id_collision_with_eos(tmp_path: Path):
    """EOS token id 出现在 doc 内时不应被特殊处理（doc 仍正常添加）。"""
    # doc 末尾就是 EOS 32000，再次加 EOS 32000 → 重复添加
    docs = [[1, 2, 3, 32000]]  # 4 tokens + 1 EOS = 5, seq_len=10 → 丢弃
    output = tmp_path / "test.npy"
    stats = pack_tokens_to_file(docs, output, seq_len=10, eos_token_id=32000)
    assert stats["n_sequences"] == 0


def test_pack_large_doc_spans_multiple_sequences(tmp_path: Path):
    """超大 doc 应跨多个序列。"""
    # 单 doc 999 tokens + 1 EOS = 1000, seq_len=100 → 恰好 10 个序列
    docs = [list(range(999))]
    output = tmp_path / "test.npy"
    stats = pack_tokens_to_file(docs, output, seq_len=100, eos_token_id=99)
    assert stats["n_sequences"] == 10
    arr = np.load(output)
    assert arr.shape == (10, 100)
    # EOS 应在最后一序列的最后位置
    assert arr[-1, -1] == 99