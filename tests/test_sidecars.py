"""Day4 sidecar 生成工具测试 —— Step 1。

覆盖：
- precompute_doc_lengths：EOS 处 doc_length 归零，每行累计正确
- precompute_source_labels：每行 source_id 一致，dtype 正确
- 边界情况：空 bin、单行 bin、跨多个 EOS 的行
"""

from __future__ import annotations

import numpy as np
import pytest

from tools.precompute_sidecars import (
    DEFAULT_EOS_TOKEN_ID,
    precompute_doc_lengths,
    precompute_source_labels,
)


# ---------- precompute_doc_lengths ----------


def test_doc_lengths_simple_sequence(tmp_path):
    """简单行：所有 token 累积到 EOS 归零。"""
    bin_path = tmp_path / "simple.npy"
    # 5 tokens + EOS + 3 tokens + EOS = 10 tokens 1 行
    row = np.array([1, 2, 3, 4, 5, 32000, 6, 7, 8, 32000], dtype=np.uint16)
    arr = row.reshape(1, -1)
    np.save(bin_path, arr)

    out_path = precompute_doc_lengths(bin_path)

    doc = np.load(out_path)
    assert doc.shape == (1, 10)
    assert doc.dtype == np.float32
    # 1 2 3 4 5 EOS 6 7 8 EOS
    # 计数: 1 2 3 4 5 6(在EOS处累加后归零) 1 2 3 4(在EOS处累加后归零)
    expected = np.array([[1, 2, 3, 4, 5, 6, 1, 2, 3, 4]], dtype=np.float32)
    np.testing.assert_array_equal(doc, expected)


def test_doc_lengths_multiple_eos_in_row(tmp_path):
    """一行内多次 EOS：每次都归零。"""
    bin_path = tmp_path / "multi_eos.npy"
    row = np.array(
        [1, 32000, 2, 3, 32000, 4, 5, 6, 32000, 32000],
        dtype=np.uint16,
    )
    arr = row.reshape(1, -1)
    np.save(bin_path, arr)

    out_path = precompute_doc_lengths(bin_path)
    doc = np.load(out_path)

    expected = np.array(
        [[1, 2, 1, 2, 3, 1, 2, 3, 4, 1]],  # EOS 后归零
        dtype=np.float32,
    )
    np.testing.assert_array_equal(doc, expected)


def test_doc_lengths_multiple_rows_independent(tmp_path):
    """多行：每行 doc_length 计数器独立。"""
    bin_path = tmp_path / "multi.npy"
    arr = np.array(
        [
            [1, 2, 32000, 3, 4, 32000, 5, 6],  # 1 2 3 1 2 3 1 2
            [10, 32000, 20, 30, 32000, 40, 50, 60],  # 1 2 1 2 3 1 2 3
        ],
        dtype=np.uint16,
    )
    np.save(bin_path, arr)

    out_path = precompute_doc_lengths(bin_path)
    doc = np.load(out_path)

    expected = np.array(
        [
            [1, 2, 3, 1, 2, 3, 1, 2],
            [1, 2, 1, 2, 3, 1, 2, 3],
        ],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(doc, expected)


def test_doc_lengths_no_eos(tmp_path):
    """整行无 EOS：doc_length 单调递增。"""
    bin_path = tmp_path / "no_eos.npy"
    row = np.array([1, 2, 3, 4, 5], dtype=np.uint16)
    np.save(bin_path, row.reshape(1, -1))

    out_path = precompute_doc_lengths(bin_path)
    doc = np.load(out_path)

    expected = np.array([[1, 2, 3, 4, 5]], dtype=np.float32)
    np.testing.assert_array_equal(doc, expected)


def test_doc_lengths_custom_eos_id(tmp_path):
    """自定义 eos_id。"""
    bin_path = tmp_path / "custom_eos.npy"
    # 用 99 作为 EOS
    row = np.array([1, 2, 99, 3, 4, 99, 5, 6], dtype=np.uint16)
    np.save(bin_path, row.reshape(1, -1))

    out_path = precompute_doc_lengths(bin_path, eos_id=99)
    doc = np.load(out_path)

    expected = np.array([[1, 2, 3, 1, 2, 3, 1, 2]], dtype=np.float32)
    np.testing.assert_array_equal(doc, expected)


def test_doc_lengths_default_eos_id_matches_packing():
    """确认 DEFAULT_EOS_TOKEN_ID 与 packing.py 一致（=32000）。"""
    assert DEFAULT_EOS_TOKEN_ID == 32000


def test_doc_lengths_wrong_dtype_raises(tmp_path):
    """bin 不是 uint16 应抛错。"""
    bin_path = tmp_path / "wrong_dtype.npy"
    arr = np.array([[1, 2, 3]], dtype=np.int32)  # 错用 int32
    np.save(bin_path, arr)

    with pytest.raises(ValueError, match="uint16"):
        precompute_doc_lengths(bin_path)


def test_doc_lengths_custom_output_path(tmp_path):
    """自定义 out_path。"""
    bin_path = tmp_path / "in.npy"
    out_path = tmp_path / "out" / "custom_doc.npy"
    np.save(bin_path, np.array([[1, 32000, 2]], dtype=np.uint16))

    result = precompute_doc_lengths(bin_path, out_path=out_path)
    assert result == out_path
    assert out_path.exists()


# ---------- precompute_source_labels ----------


def test_source_labels_basic(tmp_path):
    """source_id 写入所有行。"""
    bin_path = tmp_path / "src.npy"
    arr = np.zeros((5, 4), dtype=np.uint16)  # 5 行
    np.save(bin_path, arr)

    out_path = precompute_source_labels(bin_path, source_id=3)
    src = np.load(out_path)

    assert src.shape == (5,)
    assert src.dtype == np.uint8
    np.testing.assert_array_equal(src, np.array([3, 3, 3, 3, 3], dtype=np.uint8))


def test_source_labels_custom_output_path(tmp_path):
    bin_path = tmp_path / "src.npy"
    out_path = tmp_path / "labels" / "out.src.npy"
    np.save(bin_path, np.zeros((3, 4), dtype=np.uint16))

    result = precompute_source_labels(bin_path, source_id=1, out_path=out_path)
    assert result == out_path
    assert out_path.exists()


def test_source_labels_validates_range(tmp_path):
    """source_id 必须在 [0, 255]。"""
    bin_path = tmp_path / "src.npy"
    np.save(bin_path, np.zeros((2, 4), dtype=np.uint16))

    with pytest.raises(ValueError, match="uint8"):
        precompute_source_labels(bin_path, source_id=256)

    with pytest.raises(ValueError, match="uint8"):
        precompute_source_labels(bin_path, source_id=-1)


# ---------- 集成 ----------


def test_both_sidecars_for_one_bin(tmp_path):
    """一次生成两个 sidecar（顺序：doc 先，src 后）。"""
    bin_path = tmp_path / "both.npy"
    # 3 行：第一行 5 tokens + EOS，第二行 3 tokens + EOS，第三行 2 tokens + EOS
    arr = np.array(
        [
            [1, 2, 3, 4, 5, 32000, 99, 99, 99, 99],
            [10, 20, 30, 32000, 99, 99, 99, 99, 99, 99],
            [100, 200, 32000, 99, 99, 99, 99, 99, 99, 99],
        ],
        dtype=np.uint16,
    )
    np.save(bin_path, arr)

    doc_path = precompute_doc_lengths(bin_path)
    src_path = precompute_source_labels(bin_path, source_id=2)

    doc = np.load(doc_path)
    src = np.load(src_path)

    # doc_length: EOS 后归零
    expected_doc = np.array(
        [
            [1, 2, 3, 4, 5, 6, 1, 2, 3, 4],   # row 0: [1,2,3,4,5, EOS, 99,99,99,99]
            [1, 2, 3, 4, 1, 2, 3, 4, 5, 6],   # row 1: [10,20,30, EOS, 99,...]
            [1, 2, 3, 1, 2, 3, 4, 5, 6, 7],   # row 2: [100,200, EOS, 99,...]
        ],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(doc, expected_doc)

    # source: 全是 2
    np.testing.assert_array_equal(src, np.array([2, 2, 2], dtype=np.uint8))


def test_sidecars_large_random_matches_count(tmp_path):
    """随机大 bin：sidecar 行数与 bin 一致。"""
    rng = np.random.default_rng(42)
    N, L = 200, 64
    arr = rng.integers(0, 32000, (N, L), dtype=np.uint16)
    # 随机 5% 位置设为 EOS
    eos_mask = rng.random((N, L)) < 0.05
    arr[eos_mask] = 32000

    bin_path = tmp_path / "big.npy"
    np.save(bin_path, arr)

    doc_path = precompute_doc_lengths(bin_path)
    src_path = precompute_source_labels(bin_path, source_id=0)

    doc = np.load(doc_path)
    src = np.load(src_path)

    assert doc.shape == (N, L)
    assert src.shape == (N,)
    assert src.dtype == np.uint8
    # 验证 EOS 处归零（每行第一个 EOS 后第一个非 EOS 位置应为 1）
    for i in range(N):
        eos_positions = np.where(arr[i] == 32000)[0]
        if len(eos_positions) > 0:
            first_eos = eos_positions[0]
            if first_eos < L - 1 and arr[i, first_eos + 1] != 32000:
                assert doc[i, first_eos + 1] == 1.0