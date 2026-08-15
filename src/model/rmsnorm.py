"""RMSNorm —— Day5 Step 1。

无偏置 RMSNorm（Llama 2 / DeepSeek V3 风格）：
    y = x / RMS(x) * weight
    RMS(x) = sqrt(mean(x^2) + eps)
    weight shape = (D,)，无 bias。

设计：
- **Pre-norm placement**：残差外侧预归一化（缓解深层梯度消失）。
  调用方：y = x + sublayer(rmsnorm(x))
- **fp32 内计算**：mean(x^2) 在 fp32 下做，最后 cast 回输入 dtype（避免 BF16 训练时
  RMS 累积误差导致 NaN）
- **不引入额外参数**（除 weight）

性能 / 稳定性要点：
- **`keepdim=True`**：广播到 (..., 1) 让 (x / rms) 形状正确
- **`rsqrt` 而非 `1/sqrt`**：CUDA kernel 优化更佳；CPU 上差异小
- **不 clamp**：x=0 时 RMS=0 → division by 0 → NaN。eps 兜底（默认 1e-6）
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """无偏置 RMSNorm。"""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward: y = x / RMS(x) * weight.

        Args:
            x: (..., D) tensor where D == self.dim.

        Returns:
            same shape & dtype as x.
        """
        if x.shape[-1] != self.dim:
            raise ValueError(
                f"input last dim {x.shape[-1]} != norm dim {self.dim}"
            )

        # fp32 内计算（BF16 训练时保护）
        orig_dtype = x.dtype
        x_fp32 = x.float()
        rms = x_fp32.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        out = x_fp32 * rms
        # 乘 weight（fp32）后一次性 cast 回原 dtype。
        # 旧实现先 cast 再乘会引入一次 bf16 舍入（且 bf16*fp32 又提升回 fp32 再 cast），
        # 等价于多一次中间舍入；单次 cast 与测试参考公式 (x.float()*rms*w).to(dtype) 一致。
        return (out * self.weight).to(orig_dtype)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, eps={self.eps}"