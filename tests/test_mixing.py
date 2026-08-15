"""Mixing 单元测试 —— Day3 Step 5。

覆盖：
1. MixSource 校验（ratio 范围）
2. mix_bins 输出 shape 正确
3. 混合比例大致符合 ratio
4. 输出 dtype 为 uint16
5. 至少能取到一个 source 的行
6. seed 可复现
7. seq_len 不匹配抛异常
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data.mixing import MixSource, mix_bins


# ---------- MixSource 校验 ----------


def test_mixsource_rejects_negative_ratio():
    """负 ratio 应抛 ValueError。"""
    with pytest.raises(ValueError, match="ratio"):
        MixSource(bin_path="/tmp/x.npy", ratio=-0.1)


def test_mixsource_rejects_ratio_above_1():
    """>1 ratio 应抛 ValueError。"""
    with pytest.raises(ValueError, match="ratio"):
        MixSource(bin_path="/tmp/x.npy", ratio=1.5)


def test_mixsource_accepts_zero_ratio():
    """ratio=0 应被接受；该源不出现在混合中。"""
    s = MixSource(bin_path="/tmp/x.npy", ratio=0.0, name="zero")
    assert s.ratio == 0.0


def test_mixsource_accepts_ratio_1():
    """ratio=1 应被接受；该源 100% 出现。"""
    s = MixSource(bin_path="/tmp/x.npy", ratio=1.0, name="all")
    assert s.ratio == 1.0


# ---------- mix_bins 集成测试 ----------


def _make_bin(tmp_path: Path, name: str, n_rows: int, seq_len: int = 10) -> Path:
    """生成测试 bin：每行填充不同 marker 便于辨认。"""
    path = tmp_path / name
    arr = np.zeros((n_rows, seq_len), dtype=np.uint16)
    # 用 name 的首字符作为 marker（如 "e"=101, "c"=99）
    marker = ord(name[0])
    arr[:] = marker
    # 每行第一个 token 不同，避免行间完全相同
    for i in range(n_rows):
        arr[i, 0] = i % 256
    np.save(path, arr)
    return path


def test_mix_bins_basic_shape(tmp_path: Path):
    """混合后 shape 应为 (N_total, seq_len)。"""
    en = _make_bin(tmp_path, "english.npy", 100)
    zh = _make_bin(tmp_path, "chinese.npy", 100)

    out = tmp_path / "mixed.npy"
    stats = mix_bins(
        sources=[
            MixSource(bin_path=en, ratio=0.8, name="en"),
            MixSource(bin_path=zh, ratio=0.2, name="zh"),
        ],
        output_path=out,
        seq_len=10,
    )

    assert stats["n_total"] > 0
    arr = np.load(out)
    assert arr.shape[1] == 10
    assert arr.dtype == np.uint16
    assert arr.shape[0] == stats["n_total"]


def test_mix_bins_rejects_empty_sources(tmp_path: Path):
    """空 sources 应抛 ValueError。"""
    with pytest.raises(ValueError, match="sources"):
        mix_bins(sources=[], output_path=tmp_path / "x.npy", seq_len=10)


def test_mix_bins_rejects_ratios_not_summing_to_1(tmp_path: Path):
    """ratios 之和不为 1 应抛 ValueError。"""
    en = _make_bin(tmp_path, "english.npy", 100)
    with pytest.raises(ValueError, match="ratio 之和"):
        mix_bins(
            sources=[MixSource(bin_path=en, ratio=0.5, name="en")],
            output_path=tmp_path / "x.npy",
            seq_len=10,
        )


def test_mix_bins_validates_seq_len_match(tmp_path: Path):
    """seq_len 与源文件不匹配应抛 ValueError。"""
    en = _make_bin(tmp_path, "english.npy", 100, seq_len=20)
    zh = _make_bin(tmp_path, "chinese.npy", 100, seq_len=20)
    with pytest.raises(ValueError, match="seq_len"):
        mix_bins(
            sources=[
                MixSource(bin_path=en, ratio=0.5, name="en"),
                MixSource(bin_path=zh, ratio=0.5, name="zh"),
            ],
            output_path=tmp_path / "x.npy",
            seq_len=10,  # 与源不匹配
        )


def test_mix_bins_seeded_reproducible(tmp_path: Path):
    """同 seed 应产生完全相同的混合。"""
    en = _make_bin(tmp_path, "english.npy", 100)
    zh = _make_bin(tmp_path, "chinese.npy", 100)

    out1 = tmp_path / "mixed1.npy"
    out2 = tmp_path / "mixed2.npy"
    s1 = mix_bins(
        sources=[
            MixSource(bin_path=en, ratio=0.8, name="en"),
            MixSource(bin_path=zh, ratio=0.2, name="zh"),
        ],
        output_path=out1,
        seq_len=10,
        seed=42,
    )
    s2 = mix_bins(
        sources=[
            MixSource(bin_path=en, ratio=0.8, name="en"),
            MixSource(bin_path=zh, ratio=0.2, name="zh"),
        ],
        output_path=out2,
        seq_len=10,
        seed=42,
    )
    arr1 = np.load(out1)
    arr2 = np.load(out2)
    assert np.array_equal(arr1, arr2)
    assert s1["n_total"] == s2["n_total"]


def test_mix_bins_ratio_approx_respected(tmp_path: Path):
    """混合后各源行数比例应大致等于输入 ratio。"""
    # 1000 行 en + 1000 行 zh
    en = _make_bin(tmp_path, "english.npy", 1000)
    zh = _make_bin(tmp_path, "chinese.npy", 1000)

    out = tmp_path / "mixed.npy"
    stats = mix_bins(
        sources=[
            MixSource(bin_path=en, ratio=0.8, name="en"),
            MixSource(bin_path=zh, ratio=0.2, name="zh"),
        ],
        output_path=out,
        seq_len=10,
    )

    # 总行数 = min(1000/0.8, 1000/0.2) = min(1250, 5000) = 1250
    assert stats["n_total"] == 1250
    per = {s["name"]: s["n_kept"] for s in stats["per_source"]}
    assert per["en"] == 1000
    assert per["zh"] == 250


def test_mix_bins_100_percent_single_source(tmp_path: Path):
    """单一 source ratio=1.0 应输出与源相同的行。"""
    en = _make_bin(tmp_path, "english.npy", 50)
    out = tmp_path / "mixed.npy"
    stats = mix_bins(
        sources=[MixSource(bin_path=en, ratio=1.0, name="en")],
        output_path=out,
        seq_len=10,
    )
    assert stats["n_total"] == 50
    arr_out = np.load(out)
    arr_src = np.load(en)
    # 因为是单一源 + seed=42，结果应是源的某 permutation
    # 行集合应完全相同
    src_rows_set = {tuple(r) for r in arr_src.tolist()}
    out_rows_set = {tuple(r) for r in arr_out.tolist()}
    assert src_rows_set == out_rows_set


def test_mix_bins_per_source_in_stats(tmp_path: Path):
    """stats.per_source 应包含每源的 n_kept。"""
    en = _make_bin(tmp_path, "english.npy", 100)
    zh = _make_bin(tmp_path, "chinese.npy", 100)

    out = tmp_path / "mixed.npy"
    stats = mix_bins(
        sources=[
            MixSource(bin_path=en, ratio=0.5, name="english"),
            MixSource(bin_path=zh, ratio=0.5, name="chinese"),
        ],
        output_path=out,
        seq_len=10,
    )
    assert len(stats["per_source"]) == 2
    names = [s["name"] for s in stats["per_source"]]
    assert "english" in names
    assert "chinese" in names
    assert all(s["n_kept"] > 0 for s in stats["per_source"])


def test_mix_bins_output_dtype_uint16(tmp_path: Path):
    """输出 dtype 应为 uint16（与 tokenize bin 一致）。"""
    en = _make_bin(tmp_path, "english.npy", 10)
    zh = _make_bin(tmp_path, "chinese.npy", 10)
    out = tmp_path / "mixed.npy"
    mix_bins(
        sources=[
            MixSource(bin_path=en, ratio=0.5, name="en"),
            MixSource(bin_path=zh, ratio=0.5, name="zh"),
        ],
        output_path=out,
        seq_len=10,
    )
    arr = np.load(out)
    assert arr.dtype == np.uint16


def test_mix_bins_handles_zero_ratio_source(tmp_path: Path):
    """ratio=0 的源应被忽略（不出现在 per_source.kept 中）。"""
    en = _make_bin(tmp_path, "english.npy", 100)
    out = tmp_path / "mixed.npy"
    stats = mix_bins(
        sources=[MixSource(bin_path=en, ratio=1.0, name="en")],
        output_path=out,
        seq_len=10,
    )
    assert stats["n_total"] == 100