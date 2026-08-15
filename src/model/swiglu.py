"""SwiGLU FFN —— Day5 Step 3。

公式：
    y = (silu(x @ W_gate) * (x @ W_up)) @ W_down
    = silu(x W_gate) ⊙ (x W_up) @ W_down

结构：
    W_gate_up: (D, 2F)  D=hidden, F=intermediate（前 F 行 = gate，后 F 行 = up，融合一次 GEMM）
    W_down:    (F, D)

CLAUDE.md 锁定：D=2048, F=8704（无 bias）。

性能 / 稳定性要点：
- **无 bias**：Linear 全部 `bias=False`，比有 bias 省 2F+D 参数 + 减少 3 个加法
- **gate 与 up 融合**：w_gate + w_up 合并为单个 Linear(D, 2F)，一次 GEMM（M×K×N 更大，
  tensor-core 利用率更高），比两个独立投影快 ~10%。代价是 param 布局变化
  （w_gate_up.weight 前 F 行 = gate，后 F 行 = up；无现存 checkpoint，不影响加载）
- **fp32 silu 在 BF16 下可能溢出**：x 极大时 silu(x) = x * sigmoid(x) ≈ x；
  训练时若 fp16/BF16 下 x 爆 NaN，可考虑 clamp x 到 [-30, 30]
- **权重 init**：Linear 默认 kaiming_uniform_（a=sqrt(5)），
  对 GLU 激活可能略大但实践中稳定（DeepSeek V3 也用默认 init）
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    """SwiGLU FFN: y = silu(x W_gate) ⊙ (x W_up) @ W_down（gate/up 融合版）。"""

    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        bias: bool = False,
    ) -> None:
        """Args:
        hidden_dim: 输入/输出维度 D（=2048）。
        intermediate_dim: 中间维度 F（=8704）。
        bias: 是否使用 bias。CLAUDE.md 锁定为 False。
        """
        super().__init__()
        if hidden_dim <= 0 or intermediate_dim <= 0:
            raise ValueError(
                f"dims must be positive, got hidden={hidden_dim} intermediate={intermediate_dim}"
            )
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim

        # 融合 gate/up：一次 GEMM 产出 2F，前 F = gate，后 F = up
        self.w_gate_up = nn.Linear(hidden_dim, 2 * intermediate_dim, bias=bias)
        self.w_down = nn.Linear(intermediate_dim, hidden_dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward.

        Args:
            x: (..., hidden_dim) tensor.

        Returns:
            same shape & dtype as x.
        """
        if x.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"input last dim {x.shape[-1]} != hidden_dim {self.hidden_dim}"
            )

        gate_up = self.w_gate_up(x)  # (..., 2F)
        gate, up = gate_up.chunk(2, dim=-1)
        out = self.w_down(F.silu(gate) * up)
        return out

    def extra_repr(self) -> str:
        return (
            f"hidden_dim={self.hidden_dim}, "
            f"intermediate_dim={self.intermediate_dim}, "
            f"bias={self.w_gate_up.bias is not None}"
        )