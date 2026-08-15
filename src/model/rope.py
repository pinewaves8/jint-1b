"""RoPE (Rotary Position Embedding) + 分级外推 —— Day5 Step 2。

设计：
- **Standard RoPE**：q, k 在 head_dim 维度上按对旋转，频率 = 1 / theta^(2i/d)
- **分级（hierarchical）外推**：用 YaRN 风格 piecewise 缩放
  - 高频维度（波长 < 原生 ctx）：不变（保留短距离细节）
  - 低频维度（波长 > 原生 ctx）：按外推比例缩放
  - 中间维度：平滑插值
- **原生 ctx=8192 → 外推至 32768**（4x 外推，CLAUDE.md 锁定）

## 投机决策（待用户确认）

CLAUDE.md 写「分级 RoPE」但未指定具体算法。我选了 YaRN-style piecewise（高频不变 / 低频缩放）
作为默认实现。理由：
- YaRN 是当前长上下文外推事实标准，Mistral-7B-Instruct、Llama-3-8B-32K 都用它
- 「分级」字面意思贴合 piecewise（按维度段处理）
- 比 ABF（单标量缩放）更稳，比 LongRoPE（需 per-dim 训练）简单

若用户希望换 LongRoPE / NTK-aware（无段差）/ ReRoPE，告诉我即可重写。

## 性能 / 稳定性要点
- **预计算 cos/sin 缓存**：避免每步重算（高频 cosine 调用在 CPU/GPU 都贵）
- **复杂位置时预计算**：cos/sin cache 按 max_seq_len 一次性建好（内存：max_seq × head_dim × 4 bytes）
- **fp32 内计算 RoPE** + cast 回：cos/sin 精度对长位置敏感（32k 时 sin(theta * 32k) 易丢精度）
- **不修改输入**：返回 (q_rot, k_rot)，调用方拿到新 tensor

## Reference
- Su et al. 2021 (RoFormer): https://arxiv.org/abs/2104.09864
- YaRN (Peng et al. 2023): https://arxiv.org/abs/2309.00071
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    """RoPE with YaRN-style hierarchical extrapolation.

    Args:
        head_dim: per-head dimension (must be even).
        max_seq_len: maximum sequence length the model will see (default 32768).
        native_ctx: original training context length (default 8192).
        theta: base frequency (default 10000.0, Llama 2 standard).
        yarn_beta_fast: YaRN fast-transition boundary (default 32).
        yarn_beta_slow: YaRN slow-transition boundary (default 1).
        yarn_scale_factor: scale factor for extrapolation (default 1.0;
            can be tuned for very long context).
    """

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 32768,
        native_ctx: int = 8192,
        theta: float = 10000.0,
        yarn_beta_fast: float = 32.0,
        yarn_beta_slow: float = 1.0,
        yarn_scale_factor: float = 1.0,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even, got {head_dim}")
        if max_seq_len < native_ctx:
            raise ValueError(
                f"max_seq_len {max_seq_len} < native_ctx {native_ctx}; "
                f"extrapolation target must be >= native ctx"
            )
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.native_ctx = native_ctx
        self.theta = theta
        self.yarn_beta_fast = yarn_beta_fast
        self.yarn_beta_slow = yarn_beta_slow
        self.yarn_scale_factor = yarn_scale_factor

        # ===== 构建 YaRN-style 分段 inv_freq =====
        # 标准 RoPE: inv_freq[i] = 1 / theta^(2i/d), i in [0, d/2)
        inv_freq_base = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2).float() / head_dim)
        )  # (head_dim/2,)

        # YaRN 分段：按维度 wavelength 分桶
        # wavelength[i] = 2π / inv_freq[i]
        # - 高频（wavelength 小）：不变（保留短距离细节）
        # - 低频（wavelength 大）：按外推比例缩放
        # - 段边界由 yarn_beta_fast / yarn_beta_slow 控制
        wavelengths = 2 * math.pi / inv_freq_base  # (head_dim/2,)

        # ramp：从 0 到 1 的平滑过渡因子
        # ramp=0 → 完全保持原频率；ramp=1 → 完全缩放
        ramp = (
            (native_ctx / wavelengths - yarn_beta_fast)
            / (yarn_beta_slow - yarn_beta_fast)
        ).clamp(0.0, 1.0)

        # 外推比例：max_seq_len / native_ctx（再乘 yarn_scale_factor 微调）
        scale = (max_seq_len / native_ctx) * yarn_scale_factor

        # YaRN inv_freq：ramp=0 保留原值；ramp=1 用 inv_freq / scale
        # 等价于：inv_freq_yarn = inv_freq_base * (1 - ramp + ramp / scale)
        #        = inv_freq_base / (1 - ramp + ramp / scale)
        #        但 YaRN 论文原文更直接：inv_freq[i] / (ramp * scale + (1-ramp))
        inv_freq_yarn = inv_freq_base / (ramp * scale + (1.0 - ramp))

        # 注册为 buffer（不参与梯度，但随 model.to(device) 迁移）
        self.register_buffer("inv_freq", inv_freq_yarn, persistent=False)

        # ===== 预计算 cos/sin 缓存 =====
        self._build_cache(max_seq_len)

    def _build_cache(self, max_seq_len: int) -> None:
        """预计算 cos/sin cache（shape = (max_seq_len, head_dim)）。"""
        t = torch.arange(max_seq_len, dtype=torch.float32)  # (max_seq_len,)
        # freqs[t, i] = t * inv_freq[i]
        freqs = torch.outer(t, self.inv_freq.float())  # (max_seq_len, head_dim/2)

        # 拼接成 head_dim（前半 cos/sin，后半 cos/sin）
        emb = torch.cat([freqs, freqs], dim=-1)  # (max_seq_len, head_dim)
        # cos/sin cache shape = (max_seq_len, head_dim)
        self.register_buffer(
            "cos_cache", emb.cos().to(torch.float32), persistent=False
        )
        self.register_buffer(
            "sin_cache", emb.sin().to(torch.float32), persistent=False
        )

    def forward(
        self,
        q: torch.Tensor,  # (B, H_q, L, D)
        k: torch.Tensor,  # (B, H_kv, L, D)
        positions: torch.Tensor | None = None,  # (B, L) or (L,)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply RoPE to q and k.

        Args:
            q: query tensor (B, H_q, L, D) where D == head_dim.
            k: key tensor (B, H_kv, L, D).
            positions: optional explicit positions (B, L) or (L,).
                If None, assumes [0, 1, 2, ..., L-1] along L.

        Returns:
            (q_rot, k_rot) with same shapes & dtype as inputs.
        """
        D = q.shape[-1]
        if D != self.head_dim:
            raise ValueError(
                f"q last dim {D} != rope head_dim {self.head_dim}"
            )
        if k.shape[-1] != self.head_dim:
            raise ValueError(
                f"k last dim {k.shape[-1]} != rope head_dim {self.head_dim}"
            )

        L = q.shape[-2]
        if positions is None:
            positions = torch.arange(L, device=q.device, dtype=torch.long)

        # 取 cos/sin 子集
        # cos_cache shape: (max_seq_len, head_dim) → 取 [positions] → (..., L, head_dim)
        cos = self.cos_cache[positions]  # (..., L, head_dim)
        sin = self.sin_cache[positions]  # (..., L, head_dim)

        # 调整 cos/sin shape 以便广播到 (B, H, L, head_dim)
        # cos 可能是 (L, head_dim) 或 (B, L, head_dim)
        # 目标：cos[..., 1, L, head_dim]（dim -3 = 1，即 H 维）
        if cos.dim() == 2:  # (L, head_dim)
            cos = cos.unsqueeze(0).unsqueeze(0)  # → (1, 1, L, head_dim)
            sin = sin.unsqueeze(0).unsqueeze(0)
        elif cos.dim() == 3:  # (B, L, head_dim)
            cos = cos.unsqueeze(1)  # → (B, 1, L, head_dim)
            sin = sin.unsqueeze(1)

        q_rot = self._apply_rotary(q, cos, sin)
        k_rot = self._apply_rotary(k, cos, sin)

        return q_rot, k_rot

    @staticmethod
    def _apply_rotary(
        x: torch.Tensor,  # (B, H, L, D)
        cos: torch.Tensor,  # (..., L, D)
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """Apply RoPE to a single tensor.

        Formula (half-rotation):
            x_rot[..., 2i]   = x[..., 2i]   * cos[..., 2i] - x[..., 2i+1] * sin[..., 2i]
            x_rot[..., 2i+1] = x[..., 2i+1] * cos[..., 2i] + x[..., 2i]   * sin[..., 2i]

        Implementation: rotate_half swaps (2i, 2i+1) pairs,
        x_rot = x * cos + rotate_half(x) * sin.
        """
        x_rotated = RotaryEmbedding._rotate_half(x)
        # cast to cos dtype (fp32) for precision, then back to input dtype
        out = (x.float() * cos + x_rotated.float() * sin).to(x.dtype)
        return out

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        """Swap (2i, 2i+1) pairs: (-x[D/2:], x[:D/2])."""
        D = x.shape[-1]
        x1 = x[..., : D // 2]
        x2 = x[..., D // 2 :]
        return torch.cat([-x2, x1], dim=-1)

    def extra_repr(self) -> str:
        return (
            f"head_dim={self.head_dim}, max_seq_len={self.max_seq_len}, "
            f"native_ctx={self.native_ctx}, theta={self.theta}"
        )