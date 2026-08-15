"""多源 token bin 混合 —— Day3 Step 5。

把多个已 tokenize+pack 的 .npy 文件按比例 shuffle 混合成单一 mixed.npy。

设计：
- 用 numpy memmap 读源文件（120 GB 也能零拷贝读）
- 按 ratio（按行数 / 序列数）从各源采样
- 输出新 .npy（不修改原文件）

混合策略：
- 默认按序列数比例（与 token 数比例近似；序列长度固定 8192 时两者等价）
- global shuffle：把所有源的行索引 shuffle 后交错排列
- 输出仍是 shape (N_mixed, seq_len) 的 uint16 array
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass
class MixSource:
    """一个混合输入源。"""

    bin_path: str | Path
    ratio: float                  # 该源在混合中的占比（按行数 / 序列数）
    name: str = ""

    def __post_init__(self) -> None:
        if self.ratio < 0 or self.ratio > 1:
            raise ValueError(f"ratio 必须在 [0, 1]，got {self.ratio}")


def mix_bins(
    sources: Sequence[MixSource],
    output_path: str | Path,
    seq_len: int = 8192,
    seed: int = 42,
) -> dict:
    """混合多个 token bin 为单一输出文件。

    Args:
        sources: 多个 MixSource，按 ratio 加权采样
        output_path: 输出 .npy 路径
        seq_len: 每行序列长度（仅校验用）
        seed: 随机种子（可复现）

    Returns:
        stats dict：{n_total, per_source, output_path}
    """
    if not sources:
        raise ValueError("sources 不能为空")
    total_ratio = sum(s.ratio for s in sources)
    if abs(total_ratio - 1.0) > 0.01:
        raise ValueError(f"各源 ratio 之和应为 1.0，got {total_ratio}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. 读取每个源的 row count（不开销内存，只读 shape）
    src_shapes: list[tuple[int, int]] = []
    for s in sources:
        # mmap_mode='r' 不加载数据到内存，只读 header
        arr = np.load(s.bin_path, mmap_mode="r")
        if arr.ndim != 2 or arr.shape[1] != seq_len:
            raise ValueError(
                f"seq_len mismatch: {s.bin_path} shape {arr.shape} "
                f"!= expected (N, {seq_len})"
            )
        src_shapes.append(arr.shape)
        del arr  # 立即释放 mmap handle

    # 2. 计算每个源的最终行数
    #    总目标行数 N = min(src_rows / ratio) over all sources（最小源决定上限）
    src_n_rows = [shape[0] for shape in src_shapes]
    n_per_row = [n / s.ratio for n, s in zip(src_n_rows, sources)]
    n_total = int(min(n_per_row))
    n_per_src = [int(n_total * s.ratio) for s in sources]

    # 3. shuffle 每个源的行索引
    rng = np.random.default_rng(seed)
    src_indices = [rng.permutation(n)[:k] for n, k in zip(src_n_rows, n_per_src)]

    # 4. 交错合并：把所有选中的行索引 concat 成全局 sequence，shuffle
    all_indices: list[tuple[int, int]] = []  # (source_id, row_in_source)
    for src_id, indices in enumerate(src_indices):
        for idx in indices:
            all_indices.append((src_id, int(idx)))

    # shuffle 全局顺序
    all_indices_arr = np.array(all_indices, dtype=np.int64)
    perm = rng.permutation(len(all_indices_arr))
    all_indices_arr = all_indices_arr[perm]

    # 5. 写入输出（chunked 以避免一次性占用大量内存）
    CHUNK = 1000  # 每次处理 1000 行
    output_rows: list[np.ndarray] = []

    src_arrays = [np.load(s.bin_path, mmap_mode="r") for s in sources]
    try:
        for chunk_start in range(0, len(all_indices_arr), CHUNK):
            chunk_end = min(chunk_start + CHUNK, len(all_indices_arr))
            chunk_idx = all_indices_arr[chunk_start:chunk_end]

            # 把 (src_id, row) 拆开，分别 gather
            chunk_rows = np.zeros((len(chunk_idx), seq_len), dtype=np.uint16)
            for i, (src_id, row) in enumerate(chunk_idx):
                chunk_rows[i] = src_arrays[src_id][row]
            output_rows.append(chunk_rows)
    finally:
        for arr in src_arrays:
            del arr

    out = np.concatenate(output_rows, axis=0)
    np.save(output_path, out)

    stats = {
        "n_total": int(out.shape[0]),
        "seq_len": int(out.shape[1]),
        "per_source": [
            {"name": s.name, "ratio": s.ratio, "n_kept": n}
            for s, n in zip(sources, n_per_src)
        ],
        "output_path": str(output_path),
        "output_shape": list(out.shape),
        "seed": seed,
    }
    return stats