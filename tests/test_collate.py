"""Day4 collate 测试 —— Step 4。

覆盖：
- 基础 collate：input_ids stack 到 (B, L)
- 包含 source_id / doc_length 时正确 stack
- 不含 sidecar 时不输出对应字段
- 边界：单样本 batch / 混合 sidecar 应抛错 / 空 batch 应抛错
"""

from __future__ import annotations

import pytest
import torch

from src.data.collate import collate_packed_sequences


def _make_sample(seq_len=8, source_id=None, with_doc=False):
    """构造一个样本 dict。"""
    sample = {
        "input_ids": torch.arange(seq_len, dtype=torch.long),
    }
    if source_id is not None:
        sample["source_id"] = source_id
    if with_doc:
        sample["doc_length"] = torch.ones(seq_len, dtype=torch.float32)
    return sample


# ---------- 基础 collate ----------


def test_collate_basic():
    """3 个 sample 合并 → (3, 8) input_ids。"""
    batch = [_make_sample() for _ in range(3)]
    out = collate_packed_sequences(batch)

    assert "input_ids" in out
    assert out["input_ids"].shape == (3, 8)
    assert out["input_ids"].dtype == torch.long
    # 行 0,1,2 各自是 [0..7]
    for i in range(3):
        torch.testing.assert_close(out["input_ids"][i], torch.arange(8, dtype=torch.long))


def test_collate_single_sample():
    """单样本 batch → (1, L)。"""
    out = collate_packed_sequences([_make_sample()])
    assert out["input_ids"].shape == (1, 8)


def test_collate_empty_raises():
    """空 batch 应抛 ValueError。"""
    with pytest.raises(ValueError, match="non-empty"):
        collate_packed_sequences([])


# ---------- source_id ----------


def test_collate_with_source_id():
    """含 source_id → output 增加 source_id LongTensor。"""
    batch = [_make_sample(source_id=i) for i in range(4)]
    out = collate_packed_sequences(batch)

    assert "source_id" in out
    assert out["source_id"].shape == (4,)
    assert out["source_id"].dtype == torch.long
    torch.testing.assert_close(out["source_id"], torch.tensor([0, 1, 2, 3], dtype=torch.long))


def test_collate_without_source_id():
    """不含 source_id → output 不应有该字段。"""
    out = collate_packed_sequences([_make_sample()])
    assert "source_id" not in out


def test_collate_mixed_source_raises():
    """batch 内有的有 source 有的没有应抛错（避免下游训练时混淆）。"""
    batch = [_make_sample(source_id=0), _make_sample()]  # 第二个没 source
    with pytest.raises(ValueError, match="source_id"):
        collate_packed_sequences(batch)


# ---------- doc_length ----------


def test_collate_with_doc_length():
    """含 doc_length → output 增加 doc_length FloatTensor。"""
    batch = [_make_sample(with_doc=True) for _ in range(2)]
    out = collate_packed_sequences(batch)

    assert "doc_length" in out
    assert out["doc_length"].shape == (2, 8)
    assert out["doc_length"].dtype == torch.float32
    # 验证值（全部 1.0）
    assert torch.all(out["doc_length"] == 1.0)


def test_collate_without_doc_length():
    """不含 doc_length → output 不应有该字段。"""
    out = collate_packed_sequences([_make_sample()])
    assert "doc_length" not in out


def test_collate_mixed_doc_raises():
    """batch 内 doc_length 出现不一致应抛错。"""
    batch = [_make_sample(with_doc=True), _make_sample()]
    with pytest.raises(ValueError, match="doc_length"):
        collate_packed_sequences(batch)


# ---------- 同时 source + doc ----------


def test_collate_full_sidecars():
    """source_id + doc_length 同时存在。"""
    batch = [_make_sample(source_id=i, with_doc=True) for i in range(3)]
    out = collate_packed_sequences(batch)

    assert out["input_ids"].shape == (3, 8)
    assert out["source_id"].tolist() == [0, 1, 2]
    assert out["doc_length"].shape == (3, 8)


# ---------- shape 不一致 ----------


def test_collate_shape_mismatch_raises():
    """样本 input_ids 长度不一致应抛错（torch.stack 抛 RuntimeError）。"""
    batch = [_make_sample(seq_len=8), _make_sample(seq_len=10)]
    # torch.stack raises RuntimeError on shape mismatch; we accept either
    # RuntimeError (from torch) or ValueError (custom check).
    with pytest.raises((RuntimeError, ValueError)):
        collate_packed_sequences(batch)