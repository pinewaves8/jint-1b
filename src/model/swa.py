"""Sliding Window Attention (SWA) + Layered Hybrid SWA —— Day7 Step 1。

## 设计

### SWA mask
位置 i 的 query 只能 attend 到位置 [max(0, i - W + 1), i] 的 key：
- causal：j > i → -inf
- window：j < i - W + 1 → -inf

返回 (L_q, L_k) shape 加性 mask：0 表示 valid，-inf 表示 masked。

### LayeredHybridSWA（CLAUDE.md：「分层混合滑动窗口 SWA」）
按 layer index 决定 window size：
- 例：`layers=[(0, 13, 4096), (13, 26, None)]`
  - 0-12 层：SWA w=4096
  - 13-25 层：global（window=None）

26 层配置（CLAUDE.md 锁定）：
- 底层（0-12）：SWA w=4096
- 顶层（13-25）：global attention

## 性能 / 稳定性要点
- **mask dtype 与 attention logits 对齐**：fp32 logits 时 mask 用 fp32，BF16 logits 用 BF16
  （避免 dtype mismatch 加法失败）
- **mask shape = (L_q, L_k)**：attention 模块内部 broadcast 到 (B, H, L_q, L_k)
- **window > L 时退化为 causal**：自动处理
- **window=None 表示 global**：等价于纯 causal mask

## Day6 → Day7 演进
- Day6 GQA/MLA：单 causal mask
- Day7 GQA/MLA：swa_window_size 参数传入，自动构建 SWA causal mask
"""

from __future__ import annotations

import functools
from typing import Optional

import torch


def sliding_window_causal_mask(
    L_q: int,
    L_k: int,
    window_size: Optional[int],
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Construct sliding-window causal mask.

    Args:
        L_q: query length.
        L_k: key length.
        window_size: window size W. None means global attention.
            If W >= L_k, equivalent to pure causal mask.
        device: mask device.
        dtype: mask dtype (match attention logits dtype).

    Returns:
        (L_q, L_k) additive mask. 0 = valid, -inf = masked.

    Note:
        Cross-attention (L_q != L_k) is supported:
        - causal: j > i → mask (j > i only when i < L_q)
        - window: j < i - W + 1 → mask
        For typical training (L_q == L_k), both apply uniformly.

    Performance:
        结果按 (L_q, L_k, window, device, dtype) 模块级缓存 —— 26 层同窗口共享同一张 mask。
        旧实现每层每步重建 (L,L) 矩阵（L=8192 时每层 ~3×268MB 瞬时分配），是训练峰值显存的
        隐形杀手。缓存后只建一次，后续是引用。

        Caveat: 缓存持有 device 张量引用；单卡训练场景安全。跨 device 迁移需自行清缓存。
    """
    if window_size is not None and window_size <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}")

    return _cached_causal_swa_mask(L_q, L_k, window_size, device, dtype)


def sliding_window_causal_mask_with_offset(
    L_q: int,
    L_k: int,
    window_size: Optional[int],
    query_offset: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """带 query 绝对位置偏移的 SWA causal mask（decode 增量路径用）。

    与 sliding_window_causal_mask 的区别：
    - 那里假设 query 行 i 位于绝对位置 i（训练 L_q==L_k 成立）；
    - decode 时 query 块在序列末尾，行 i 位于绝对位置 query_offset + i。
      若沿用旧版，L_q=1 时窗口判断 `0 - j > W-1` 永假 → 错误地放行全部 key。

    query_offset=0 时结果与 sliding_window_causal_mask 一致（未缓存，decode 用）。

    Returns:
        (L_q, L_k) 加性 mask：0 valid，-inf masked。
    """
    if window_size is not None and window_size <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}")
    if query_offset < 0:
        raise ValueError(f"query_offset must be >= 0, got {query_offset}")

    q_abs = torch.arange(
        query_offset, query_offset + L_q, device=device
    ).unsqueeze(1)  # (L_q, 1)
    k_abs = torch.arange(L_k, device=device).unsqueeze(0)  # (1, L_k)

    # causal：key j <= 绝对位置 query_offset + i
    valid = k_abs <= q_abs
    # window：绝对距离 < window
    if window_size is not None and window_size < L_k:
        valid = valid & (q_abs - k_abs < window_size)

    mask = torch.full((L_q, L_k), float("-inf"), device=device, dtype=dtype)
    return mask.masked_fill(valid, 0.0)


@functools.lru_cache(maxsize=64)
def _cached_causal_swa_mask(
    L_q: int,
    L_k: int,
    window_size: Optional[int],
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """构建并缓存 (L_q, L_k) 加性 mask。

    纯 causal 基底（window=None 或 window>=L_k 时即最终结果）；
    SWA 层额外 masked_fill 窗口外（i - j > W - 1）的位置。
    """
    base = torch.triu(
        torch.full((L_q, L_k), float("-inf"), device=device, dtype=dtype),
        diagonal=1,
    )
    if window_size is None or window_size >= L_k:
        return base

    positions_i = torch.arange(L_q, device=device).unsqueeze(1)  # (L_q, 1)
    positions_j = torch.arange(L_k, device=device).unsqueeze(0)  # (1, L_k)
    return base.masked_fill(
        positions_i - positions_j > window_size - 1, float("-inf")
    )


class LayeredHybridSWA:
    """Config for layered hybrid sliding-window attention.

    Maps layer index → window size (or None for global).

    Args:
        layers: list of (start_layer, end_layer, window_size).
            - end_layer is exclusive.
            - window_size=int: SWA with that window.
            - window_size=None: global attention.
            - layers must cover [0, total_layers) without overlap.

    Usage:
        >>> cfg = LayeredHybridSWA([(0, 13, 4096), (13, 26, None)])
        >>> cfg.get_window_size(5)   # 4096
        4096
        >>> cfg.get_window_size(20)  # None
        None
    """

    def __init__(self, layers: list[tuple[int, int, Optional[int]]]) -> None:
        if not layers:
            raise ValueError("layers must be non-empty")
        # Validate and sort by start_layer
        sorted_layers = sorted(layers, key=lambda x: x[0])
        # Check coverage [0, ?)
        if sorted_layers[0][0] != 0:
            raise ValueError(
                f"first layer range must start at 0, got {sorted_layers[0][0]}"
            )
        # Check no gaps, no overlap
        for i in range(len(sorted_layers) - 1):
            start_i, end_i, _ = sorted_layers[i]
            start_next, _, _ = sorted_layers[i + 1]
            if end_i != start_next:
                raise ValueError(
                    f"layer range gap or overlap: [{start_i}, {end_i}) -> [{start_next}, ...)"
                )
            if end_i > start_next:
                raise ValueError(
                    f"layer range overlap: [{start_i}, {end_i}) and [{start_next}, ...)"
                )
        # Validate window sizes
        for start, end, w in sorted_layers:
            if w is not None and w <= 0:
                raise ValueError(
                    f"layer range [{start}, {end}) has invalid window_size={w}"
                )
            if end <= start:
                raise ValueError(
                    f"layer range [{start}, {end}) has end <= start"
                )

        self.layers = sorted_layers
        self.total_layers = sorted_layers[-1][1]

    def get_window_size(self, layer_idx: int) -> Optional[int]:
        """Return window size for given layer index, or None for global.

        Raises:
            ValueError: layer_idx out of range [0, total_layers).
        """
        if not 0 <= layer_idx < self.total_layers:
            raise ValueError(
                f"layer_idx {layer_idx} out of range [0, {self.total_layers})"
            )
        for start, end, w in self.layers:
            if start <= layer_idx < end:
                return w
        # Should not reach here given validation
        raise RuntimeError(f"layer_idx {layer_idx} not in any range")

    def __repr__(self) -> str:
        parts = [
            f"[{start}, {end}) w={w if w is not None else 'global'}"
            for start, end, w in self.layers
        ]
        return f"LayeredHybridSWA({' → '.join(parts)})"