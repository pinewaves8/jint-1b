# -*- coding: utf-8 -*-
"""Batch Sampler —— Day4 Step 3。

两类 sampler：

1. **IndexedBatchSampler**（单 bin）：epoch-shuffled index sampler，yield list of row indices
2. **MultiBinSampler**（多 bin）：多个 bin 按 ratio 平衡采样，每个 batch 内部来自同一 bin

设计：
- 单 bin 用法简单；多 bin 用法支持 fineweb + chinese 训练时按 80/20 比例混合
- 每个 batch 内部 row 来自同一 bin：collate 简单 + 整 batch 共享 sidecar offset
- epoch shuffle + seed 复现 + drop_last 可选

性能 / 稳定性要点：
- **mmap 句柄必须显式关闭**：`np.load(..., mmap_mode='r')` 会在内存保留 mmap 对象，
  仅靠 `del arr` 不一定立即关闭（GC 不确定性）。多 bin sampler 启动时遍历 bin_paths，
  若句柄堆积会很快耗尽 fd 上限（Windows 默认 512，Linux 默认 1024）。
  → 用 `np.memmap` + 显式 close，避免泄漏。
- **bin_indices 不预分配超大数组**：本工程规模 ~125K 行 × 8 bins，permutation 数组 ~MB 级；
  若未来扩到 10M+ 行，应改 streaming 方式（每 bin 维护 numpy random state，不存全 permutation）。
- **Generator 半途 break 安全**：consumer `break` 后，self.bin_indices 仍占内存但不写盘；
  训练循环每 epoch 重新构造 sampler，残余随 epoch 边界 GC，无泄漏。
- **seed 复现依赖 numpy Generator 而非全局 RandomState**：避免与其他模块的随机状态耦合。

为什么不直接用 PyTorch DistributedSampler / BatchSampler？
- DistributedSampler 是为分布式训练设计（按 rank 切分），单卡场景过重
- BatchSampler 不支持 ratio 控制
- 我们要的是「按 ratio 切 bin + epoch shuffle」，自实现更清晰
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from .dataset import PackedDataset


class IndexedBatchSampler:
    """单 bin 的 epoch-shuffled batch sampler。

    用法：
        ds = PackedDataset("tokenized/mixed.npy")
        sampler = IndexedBatchSampler(ds, batch_size=8, seed=42)
        for batch_indices in sampler:
            # batch_indices = [row_idx_0, row_idx_1, ...]
            batch = collate_packed_sequences([ds[i] for i in batch_indices])
    """

    def __init__(
        self,
        dataset: PackedDataset,
        batch_size: int,
        seed: int = 42,
        shuffle: bool = True,
        drop_last: bool = False,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.dataset = dataset
        self.n = len(dataset)
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """设置 epoch（每 epoch 重新 shuffle）。"""
        self.epoch = epoch

    def __len__(self) -> int:
        """每个 epoch 的 batch 数。"""
        if self.drop_last:
            return self.n // self.batch_size
        return (self.n + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        if self.shuffle:
            indices = rng.permutation(self.n).tolist()
        else:
            indices = list(range(self.n))

        step = self.batch_size
        if self.drop_last:
            indices = indices[: len(indices) - len(indices) % step]

        for i in range(0, len(indices), step):
            yield indices[i : i + step]


class MultiBinSampler:
    """多 bin 按 ratio 平衡采样。

    用法：
        sampler = MultiBinSampler(
            bin_paths=["tokenized/fineweb_edu.npy", "tokenized/chinese.npy"],
            ratios=[0.8, 0.2],
            batch_size=8,
            seed=42,
        )
        for batch in sampler:
            # batch = [(bin_id, row_idx), ...]  —— 同一 bin 内
            for bin_id, row_idx in batch:
                ds = datasets[bin_id]
                item = ds[row_idx]

    设计：
    - 每 N batches 作为一个 cycle，每个 cycle 内按 ratio 分配 bin 来源
    - 同 bin 内 row 索引 epoch-shuffle
    - 不同 bin 之间的 batch 顺序 epoch-shuffle
    - bin 耗尽则跳过该 bin（其他 bin 继续）
    """

    def __init__(
        self,
        bin_paths: Sequence[str | Path],
        ratios: Sequence[float],
        batch_size: int,
        seed: int = 42,
        shuffle: bool = True,
        drop_last: bool = False,
        cycle_size: int = 0,
    ) -> None:
        if len(bin_paths) != len(ratios):
            raise ValueError(
                f"bin_paths and ratios length must match, got {len(bin_paths)} vs {len(ratios)}"
            )
        if len(bin_paths) == 0:
            raise ValueError("bin_paths must not be empty")
        if any(r < 0 for r in ratios):
            raise ValueError(f"ratios must be non-negative, got {ratios}")
        if any(r == 0 for r in ratios):
            # ratio=0 means "never sample"; silent skip is confusing — reject explicitly
            raise ValueError(
                f"ratios must not contain 0 (omit the bin instead), got {ratios}"
            )
        ratio_sum = sum(ratios)
        if abs(ratio_sum - 1.0) > 0.01:
            raise ValueError(f"ratios must sum to 1.0, got {ratio_sum:.4f}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        self.bin_paths = [Path(p) for p in bin_paths]
        self.ratios = list(ratios)
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.epoch = 0
        # cycle_size = 0 时自动取 max(batch_size * 2, 10)
        # 保证 cycle 足够大 → ratio 分配精度 ±1 batch
        self.cycle_size = cycle_size if cycle_size > 0 else max(batch_size * 2, 10)

        # 读每个 bin 的行数（mmap，必须显式 close 避免 fd 泄漏）
        self.bin_sizes: list[int] = []
        for p in self.bin_paths:
            p = Path(p)
            if not p.exists():
                raise FileNotFoundError(f"bin 不存在: {p}")
            # np.memmap doesn't parse .npy header (treats file as flat raw bytes).
            # Use np.load(mmap_mode='r') to honor .npy format, then reach the
            # underlying mmap.mmap via .base._mmap for explicit close.
            # Without explicit close, fd accumulates across many bins/sampler rebuilds.
            try:
                arr = np.load(p, mmap_mode="r")
                if arr.dtype != np.uint16:
                    raise ValueError(
                        f"bin {p} must be uint16, got {arr.dtype}"
                    )
            except (ValueError, OSError) as e:
                raise ValueError(f"bin {p} load failed: {e}") from e
            try:
                if arr.ndim != 2:
                    raise ValueError(
                        f"bin must be 2D (N, seq_len), got shape {arr.shape}"
                    )
                self.bin_sizes.append(int(arr.shape[0]))
            finally:
                _mmap = getattr(arr, "base", None)
                if _mmap is not None and hasattr(_mmap, "_mmap"):
                    if _mmap._mmap is not None:
                        _mmap._mmap.close()
                del arr

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        """估算每个 epoch 的 batch 数：取最小 bin 的可出 batch 数 × (1/ratio)。"""
        per_bin_batches = [n // self.batch_size for n in self.bin_sizes]
        # 最小 bin 决定上限（其他 bin 不影响）。ratios 已拒绝 0，不会除零。
        candidates = [int(b / r) for b, r in zip(per_bin_batches, self.ratios)]
        return min(candidates)

    def _compute_cycle_assignments(self, rng: np.random.Generator) -> list[int]:
        """返回一个 cycle 内的 bin_id 序列（已 shuffle）。"""
        n_per_bin = [int(round(self.cycle_size * r)) for r in self.ratios]
        # rounding 修正：保证 sum == cycle_size
        diff = self.cycle_size - sum(n_per_bin)
        if diff != 0:
            # 加/减到 ratio 最大的 bin
            max_idx = self.ratios.index(max(self.ratios))
            n_per_bin[max_idx] += diff

        cycle = []
        for bin_id, n in enumerate(n_per_bin):
            cycle.extend([bin_id] * n)
        if self.shuffle:
            rng.shuffle(cycle)
        return cycle

    def __iter__(self) -> Iterator[list[tuple[int, int]]]:
        rng = np.random.default_rng(self.seed + self.epoch)

        # 每个 bin 内的 row shuffle
        bin_indices = []
        for n in self.bin_sizes:
            if self.shuffle:
                bin_indices.append(rng.permutation(n))
            else:
                bin_indices.append(np.arange(n))
        bin_ptrs = [0] * len(self.bin_paths)

        # 目标 = 完整 epoch 的 batch 数（__len__ 估算）。之前只迭代单个 cycle
        # （cycle_size 个 batch），epoch 被截短 ~1000 倍，bin 永不耗尽。
        target_batches = len(self)
        yielded = 0

        while yielded < target_batches:
            # 每个 cycle 重新算 bin 分配并 shuffle（bin 耗尽后继续下一 cycle）
            cycle = self._compute_cycle_assignments(rng)
            cycle_yielded = 0
            for bin_id in cycle:
                if yielded >= target_batches:
                    break
                n = self.bin_sizes[bin_id]
                ptr = bin_ptrs[bin_id]
                if ptr >= n:
                    # bin 已耗尽，跳过
                    continue

                end = min(ptr + self.batch_size, n)
                rows = bin_indices[bin_id][ptr:end]
                bin_ptrs[bin_id] = end

                # drop_last：跳过不满 batch
                if self.drop_last and len(rows) < self.batch_size:
                    continue

                batch = [(bin_id, int(r)) for r in rows]
                yield batch
                yielded += 1
                cycle_yielded += 1

            # 安全网：整个 cycle 一个 batch 都没产出（所有 bin 已耗尽）→ 结束
            if cycle_yielded == 0:
                break


# ---------- 工具：wrapper 让 sampler 直接 yield tensor batches（DataLoader 用）----------


def make_indexed_sampler(
    dataset: PackedDataset,
    batch_size: int,
    seed: int = 42,
    shuffle: bool = True,
    drop_last: bool = False,
) -> IndexedBatchSampler:
    """便利函数：构造单 bin IndexedBatchSampler。"""
    return IndexedBatchSampler(
        dataset=dataset,
        batch_size=batch_size,
        seed=seed,
        shuffle=shuffle,
        drop_last=drop_last,
    )