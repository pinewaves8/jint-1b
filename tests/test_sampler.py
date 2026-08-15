"""Day4 Sampler 测试 —— Step 3。

覆盖：
- IndexedBatchSampler：基础 iter / drop_last / epoch shuffle / seed 复现
- MultiBinSampler：单/多 bin 边界、ratio 分布、epoch shuffle、bin 耗尽、cycle_size
- 输入校验：ratios 不为 1.0、长度不一致、负 ratio、空 bin_paths
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data.sampler import IndexedBatchSampler, MultiBinSampler


@pytest.fixture
def sample_bin_path(tmp_path):
    """构造一个 (5, 8) 的测试 bin，返回 Path。"""
    bin_path = tmp_path / "sample.npy"
    arr = np.arange(40, dtype=np.uint16).reshape(5, 8)
    np.save(bin_path, arr)
    return bin_path


@pytest.fixture
def two_bin_paths(tmp_path):
    """构造两个 bin：bin0=100 行，bin1=30 行，seq_len=8。"""
    p0 = tmp_path / "bin0.npy"
    p1 = tmp_path / "bin1.npy"
    np.save(p0, np.zeros((100, 8), dtype=np.uint16))
    np.save(p1, np.zeros((30, 8), dtype=np.uint16))
    return [Path(p0), Path(p1)]


@pytest.fixture
def three_bin_paths(tmp_path):
    """构造三个 bin：200/100/50 行。"""
    paths = []
    for n in [200, 100, 50]:
        p = tmp_path / f"bin_{n}.npy"
        np.save(p, np.zeros((n, 8), dtype=np.uint16))
        paths.append(Path(p))
    return paths


# ======================================================================
# IndexedBatchSampler
# ======================================================================


def test_indexed_iter_count(sample_bin_path):
    """5 行 / batch_size=2 → 3 个 batch（drop_last=False，最后一个不满）。"""
    from src.data.dataset import PackedDataset

    ds = PackedDataset(sample_bin_path)
    sampler = IndexedBatchSampler(ds, batch_size=2)

    batches = list(sampler)
    assert len(batches) == 3
    assert len(batches[0]) == 2
    assert len(batches[1]) == 2
    assert len(batches[2]) == 1  # 最后一批不满


def test_indexed_iter_count_drop_last(sample_bin_path):
    """5 行 / batch_size=2 + drop_last → 2 个完整 batch。"""
    from src.data.dataset import PackedDataset

    ds = PackedDataset(sample_bin_path)
    sampler = IndexedBatchSampler(ds, batch_size=2, drop_last=True)

    batches = list(sampler)
    assert len(batches) == 2
    for b in batches:
        assert len(b) == 2


def test_indexed_no_shuffle_returns_sequential(sample_bin_path):
    """shuffle=False 时按顺序 yield。"""
    from src.data.dataset import PackedDataset

    ds = PackedDataset(sample_bin_path)
    sampler = IndexedBatchSampler(ds, batch_size=5, shuffle=False)

    batches = list(sampler)
    assert batches[0] == [0, 1, 2, 3, 4]


def test_indexed_seed_reproducible(sample_bin_path):
    """同 seed 应产出相同顺序。"""
    from src.data.dataset import PackedDataset

    ds = PackedDataset(sample_bin_path)
    s1 = IndexedBatchSampler(ds, batch_size=2, seed=42)
    s2 = IndexedBatchSampler(ds, batch_size=2, seed=42)

    b1 = list(s1)
    b2 = list(s2)
    assert b1 == b2


def test_indexed_epoch_changes_order(sample_bin_path):
    """set_epoch 改变 shuffle 顺序。"""
    from src.data.dataset import PackedDataset

    ds = PackedDataset(sample_bin_path)
    s = IndexedBatchSampler(ds, batch_size=2, seed=42, shuffle=True)
    epoch0 = list(s)
    s.set_epoch(1)
    epoch1 = list(s)

    # 应该有差别（极小概率相同，但 100% 应不同）
    assert epoch0 != epoch1
    # 但包含同一组 row
    flat0 = sorted([i for b in epoch0 for i in b])
    flat1 = sorted([i for b in epoch1 for i in b])
    assert flat0 == flat1 == [0, 1, 2, 3, 4]


def test_indexed_len_method(sample_bin_path):
    """__len__ 应与实际 batch 数对齐（drop_last=True）。"""
    from src.data.dataset import PackedDataset

    ds = PackedDataset(sample_bin_path)
    sampler = IndexedBatchSampler(ds, batch_size=2, drop_last=True)
    assert len(sampler) == 2

    sampler = IndexedBatchSampler(ds, batch_size=2, drop_last=False)
    assert len(sampler) == 3  # ceil(5/2)


def test_indexed_invalid_batch_size_raises(sample_bin_path):
    """batch_size < 1 应抛错。"""
    from src.data.dataset import PackedDataset

    ds = PackedDataset(sample_bin_path)
    with pytest.raises(ValueError, match="batch_size"):
        IndexedBatchSampler(ds, batch_size=0)


# ======================================================================
# MultiBinSampler
# ======================================================================


def test_multi_init_basic(two_bin_paths):
    """基础构造 + bin_sizes 读取正确。"""
    sampler = MultiBinSampler(
        two_bin_paths, ratios=[0.8, 0.2], batch_size=2, seed=42
    )
    assert sampler.bin_sizes == [100, 30]


def test_multi_init_mismatched_lengths_raises(two_bin_paths):
    """bin_paths 与 ratios 长度不一致应抛错。"""
    with pytest.raises(ValueError, match="length must match"):
        MultiBinSampler(two_bin_paths, ratios=[1.0], batch_size=2)


def test_multi_init_ratios_not_sum_one_raises(two_bin_paths):
    """ratios 之和不为 1.0 应抛错。"""
    with pytest.raises(ValueError, match="must sum to 1.0"):
        MultiBinSampler(two_bin_paths, ratios=[0.5, 0.3], batch_size=2)


def test_multi_init_negative_ratio_raises(two_bin_paths):
    """负 ratio 应抛错。"""
    with pytest.raises(ValueError, match="must be non-negative"):
        MultiBinSampler(two_bin_paths, ratios=[1.2, -0.2], batch_size=2)


def test_multi_init_zero_ratio_rejected(two_bin_paths):
    """ratio=0 显式拒绝（silent skip 易混淆）。"""
    with pytest.raises(ValueError, match="must not contain 0"):
        MultiBinSampler(two_bin_paths, ratios=[1.0, 0.0], batch_size=2)


def test_multi_init_empty_raises():
    """bin_paths 空应抛错。"""
    with pytest.raises(ValueError, match="must not be empty"):
        MultiBinSampler([], [], batch_size=2)


def test_multi_iter_count(two_bin_paths):
    """100 行 bin0 / 30 行 bin1 → 应能迭代出合理 batch 数。"""
    sampler = MultiBinSampler(
        two_bin_paths, ratios=[0.8, 0.2], batch_size=10, seed=42
    )
    batches = list(sampler)

    # bin0 (100/10) = 10 batches full
    # bin1 (30/10) = 3 batches full（剩下的 cycle 仍可触发 bin0）
    # 至少 10 个 batch（bin0 可全跑完）
    assert len(batches) >= 10
    # 每个 batch 来自同一 bin（bin_id 一致）
    for b in batches:
        bin_ids = {x[0] for x in b}
        assert len(bin_ids) == 1


def test_multi_ratio_distribution(three_bin_paths):
    """ratio 50/30/20 跑 100 batches，验证分布 ±10%。"""
    sampler = MultiBinSampler(
        three_bin_paths, ratios=[0.5, 0.3, 0.2], batch_size=2, seed=42, cycle_size=20
    )
    batches = list(sampler)

    counts = [0, 0, 0]
    for b in batches:
        counts[b[0][0]] += 1

    total = sum(counts)
    fractions = [c / total for c in counts]

    # cycle_size=20 → ratio 精度更高；100 batch 内 ±0.1 容差
    assert abs(fractions[0] - 0.5) < 0.1
    assert abs(fractions[1] - 0.3) < 0.1
    assert abs(fractions[2] - 0.2) < 0.1


def test_multi_seed_reproducible(two_bin_paths):
    """同 seed 应产出相同批次序列。"""
    s1 = MultiBinSampler(two_bin_paths, ratios=[0.8, 0.2], batch_size=2, seed=42)
    s2 = MultiBinSampler(two_bin_paths, ratios=[0.8, 0.2], batch_size=2, seed=42)

    b1 = list(s1)
    b2 = list(s2)

    # 比对 (bin_id, row_idx) 序列
    seq1 = [(b[0][0], [r for _, r in b]) for b in b1]
    seq2 = [(b[0][0], [r for _, r in b]) for b in b2]
    assert seq1 == seq2


def test_multi_epoch_changes_order(two_bin_paths):
    """set_epoch 改变 shuffle 顺序。"""
    s = MultiBinSampler(two_bin_paths, ratios=[0.8, 0.2], batch_size=2, seed=42, cycle_size=20)
    epoch0 = list(s)
    s.set_epoch(1)
    epoch1 = list(s)

    assert epoch0 != epoch1


def test_multi_bin_exhausted_continues(two_bin_paths):
    """bin1 耗尽后，bin0 继续。"""
    # bin1 只有 30 行，bin0 有 100 行
    # 用 99/1 ratio + cycle_size=100 让 bin1 反复被触发直至耗尽
    sampler = MultiBinSampler(
        two_bin_paths, ratios=[0.99, 0.01], batch_size=4, seed=42, cycle_size=100
    )
    batches = list(sampler)

    bin0_count = sum(1 for b in batches if b[0][0] == 0)
    bin1_count = sum(1 for b in batches if b[0][0] == 1)

    # bin1 至多 30/4 = 7 批；bin0 占绝对多数
    assert bin1_count <= 7
    total = bin0_count + bin1_count
    assert bin0_count / total > 0.8


def test_multi_drop_last_skips_partial(two_bin_paths):
    """drop_last=True 时不满 batch_size 的批次被跳过。"""
    # bin1 = 30 行 / batch=8 → 3 个完整 + 1 不满（drop）= 3
    # bin0 = 100 行 / batch=8 → 12 个完整 + 1 不满（drop）= 12
    sampler = MultiBinSampler(
        two_bin_paths, ratios=[0.1, 0.9], batch_size=8, seed=42, drop_last=True
    )
    batches = list(sampler)

    # 所有 batch 都是完整 8 个
    for b in batches:
        assert len(b) == 8


def test_multi_no_shuffle(two_bin_paths):
    """shuffle=False 时按顺序采样（bin 内 row 顺序）。"""
    sampler = MultiBinSampler(
        two_bin_paths, ratios=[0.5, 0.5], batch_size=5, seed=42,
        shuffle=False, cycle_size=10
    )
    batches = list(sampler)

    # shuffle=False 时 bin 内按 [0, 1, 2, ...] 顺序取（每 batch 5 个）
    # 所有 bin0 的 row 都应在 [0, 100) 范围内，bin1 在 [0, 30)
    for b in batches:
        bin_id, first_row = b[0]
        if bin_id == 0:
            assert 0 <= first_row < 100
        else:
            assert 0 <= first_row < 30
    # 至少跑出若干 batch
    assert len(batches) > 0


def test_multi_yields_bin_id_tuples(two_bin_paths):
    """每个 batch 项应是 (bin_id, row_idx) tuple。"""
    sampler = MultiBinSampler(
        two_bin_paths, ratios=[0.5, 0.5], batch_size=2, seed=42, cycle_size=10
    )
    for b in sampler:
        for item in b:
            assert isinstance(item, tuple)
            assert len(item) == 2
            bin_id, row_idx = item
            assert bin_id in (0, 1)
            assert isinstance(row_idx, int)
            assert 0 <= row_idx < sampler.bin_sizes[bin_id]


def test_multi_len_method(three_bin_paths):
    """__len__ 估算合理。"""
    # 200/100/50 行，ratios 0.5/0.3/0.2, batch=10
    # per_bin_batches = [20, 10, 5]
    # candidates = [20/0.5=40, 10/0.3=33, 5/0.2=25]
    # min = 25
    sampler = MultiBinSampler(
        three_bin_paths, ratios=[0.5, 0.3, 0.2], batch_size=10
    )
    assert len(sampler) == 25


def test_multi_iterates_full_epoch_not_single_cycle(tmp_path):
    """回归：epoch 不再被截断到单 cycle（cycle_size）。"""
    p0 = tmp_path / "big0.npy"
    p1 = tmp_path / "big1.npy"
    np.save(p0, np.zeros((1000, 8), dtype=np.uint16))
    np.save(p1, np.zeros((400, 8), dtype=np.uint16))
    sampler = MultiBinSampler(
        [p0, p1], ratios=[0.5, 0.5], batch_size=10, seed=42,
    )
    # default cycle_size = max(10*2, 10) = 20 → 旧实现只出 ~20 个 batch 就结束
    # __len__ = min(1000/10/0.5, 400/10/0.5) = min(200, 80) = 80
    assert len(sampler) == 80
    batches = list(sampler)
    assert len(batches) == 80, f"epoch truncated to single cycle: {len(batches)} != 80"
    # 同一 epoch 内每行至多出现一次（bin 指针单调推进）
    seen = [set(), set()]
    for b in batches:
        for bin_id, row in b:
            assert row not in seen[bin_id], f"bin {bin_id} row {row} consumed twice"
            seen[bin_id].add(row)


def test_multi_invalid_batch_size_raises(two_bin_paths):
    """batch_size < 1 应抛错。"""
    with pytest.raises(ValueError, match="batch_size"):
        MultiBinSampler(two_bin_paths, ratios=[0.5, 0.5], batch_size=0)