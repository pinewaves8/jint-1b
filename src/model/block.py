"""TransformerBlock —— Day7 Step 4。

CLAUDE.md 自研改良：「残差连接预归一化改良（RMSNorm 残差外侧）」
= 标准 pre-norm 形式：y = x + Sublayer(LN(x))
  - LN 在 sublayer 内侧（pre-norm）
  - 残差加在 sublayer 外侧（residual outside）

## 结构

```
x ──────────────────────► + ←──── residual
│                       │
└── LN ── Attn(GQA/MLA + SWA) ──┘
│
x ──────────────────────► + ←──── residual
│                       │
└── LN ── SwiGLU FFN ──────┘
```

## 设计要点

### 1. Attention 模块外置（依赖注入）
block 不绑定 GQA / MLA，attn 由调用方构造好后传入。
- Day8 Transformer 用 config 决定 attn 类型，再构造 block
- 测试时可以直接用小 attn 验证 block 数学正确性

### 2. Pre-norm
x = x + Sublayer(LN(x))
- LN 在 sublayer 输入侧，sublayer 永远看 normalized input
- 残差始终保留原始信息（即使 sublayer 数值爆炸，梯度仍可通过残差传回）
- 26 层深网必备：纯 post-norm 26 层会梯度消失

### 3. RMSNorm 用 fp32（Day5）
sublayer 输入先 fp32 norm，再 cast 回输入 dtype
与 Day5 rmsnorm.py 一致策略（避免 BF16 下数值漂移）

### 4. 注意力内部仍有 is_causal + SWA
block 透传 is_causal 给 attn（默认 True）
attn 自己内部处理 swa_window_size

## 性能 / 稳定性要点

- **fp32 RMSNorm**：与 Day5 一致
- **单次 residual add**：x = x + ... 让 autograd 看到 in-place add（节省显存）
- **不做 dropout / droppath**：Day9 训练循环 + dropout 调度器再做
- **selective checkpoint**：`checkpoint_enabled` 标志（Day10 接线）——训练时用
  `torch.utils.checkpoint.checkpoint` 包 `_forward_impl`，eval/decode 直通

## 1B 配置（Day8 装配用）
- hidden_dim = 2048
- num_query_heads = 32
- num_kv_heads = 8 (GQA)
- head_dim = 64
- latent_dim = 256 (MLA)
- ffn_dim = 8704 (SwiGLU)
- 26 层

## Reference
- Vaswani et al. 2017: Attention Is All You Need（post-norm 原始版）
- GPT-2 / LLaMA 风格 pre-norm：现代 LLM 标准
- DeepSeek V3 / Kimi K2：26 层 deep Transformer 通用做法
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .rmsnorm import RMSNorm
from .swiglu import SwiGLU


class TransformerBlock(nn.Module):
    """单层 Transformer Block（pre-norm + residual）。

    结构：
        x = x + attn(ln1(x))
        x = x + ffn(ln2(x))

    Args:
        attention: 注意力模块（已构造好）。
                   通常是 GroupedQueryAttention 或 MultiheadLatentAttention。
        hidden_dim: 输入 / 输出 dim D。
        ffn_dim: SwiGLU 中间 dim（通常 4*D 的 SwiGLU 是 8/3 * D ≈ 2.67D，这里 8704/2048 ≈ 4.25）。
        rmsnorm_eps: RMSNorm eps。
        ffn_bias: SwiGLU 是否带 bias（CLAUDE.md 锁定 False）。
    """

    def __init__(
        self,
        attention: nn.Module,
        hidden_dim: int,
        ffn_dim: int,
        rmsnorm_eps: float = 1e-6,
        ffn_bias: bool = False,
        checkpoint_enabled: bool = False,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        if ffn_dim <= 0:
            raise ValueError(f"ffn_dim must be positive, got {ffn_dim}")

        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim
        self.attention = attention

        # Pre-norm（两次：attn 前、ffn 前）
        self.attn_norm = RMSNorm(hidden_dim, eps=rmsnorm_eps)
        self.ffn_norm = RMSNorm(hidden_dim, eps=rmsnorm_eps)

        # SwiGLU FFN
        self.ffn = SwiGLU(hidden_dim, ffn_dim, bias=ffn_bias)

        # Selective checkpoint（Day10 接线）
        # 纯 Python 标志（不进 state_dict）：训练时 checkpoint，eval 时直通。
        # 用标志位而非外层 CheckpointedBlock 包裹 —— 包裹会改变参数注册路径
        # （blocks.0.attn.* → blocks.0.block.attn.*），state_dict / optimizer key 全变，
        # resume 时 strict=False 静默跳过 → 断点续训悄悄丢参数。
        self.checkpoint_enabled = checkpoint_enabled

    def forward(
        self,
        x: torch.Tensor,  # (B, L, hidden_dim)
        attention_mask: Optional[torch.Tensor] = None,  # (B, L) additive
        positions: Optional[torch.Tensor] = None,  # (B, L) or (L,)
        is_causal: bool = True,
        past_kv: object = None,
        return_kv: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, object]:
        """Forward（pre-norm + residual）。

        Args:
            past_kv: decode 增量缓存（GQA: (k,v) tuple；MLA: latent c 张量），
                     透传给 attention。
            return_kv: True 时返回缓存（prefill-with-cache 用）。

        Returns:
            past_kv 非 None 或 return_kv=True 时返回 (output, new_kv)；
            否则只返回 (B, L, hidden_dim)。
        """
        # Selective checkpoint：训练时启用 → forward 结果不保留，backward 时重算。
        # use_reentrant=False（PyTorch 2.x 推荐，与 bf16 autocast 兼容）。
        # 训练时 past_kv 恒为 None / return_kv=False，checkpoint 路径不涉及 decode。
        if self.training and self.checkpoint_enabled:
            return checkpoint(
                self._forward_impl,
                x,
                attention_mask,
                positions,
                is_causal,
                past_kv,
                return_kv,
                use_reentrant=False,
            )
        return self._forward_impl(
            x, attention_mask, positions, is_causal, past_kv, return_kv
        )

    def _forward_impl(
        self,
        x: torch.Tensor,  # (B, L, hidden_dim)
        attention_mask: Optional[torch.Tensor],  # (B, L) additive
        positions: Optional[torch.Tensor],  # (B, L) or (L,)
        is_causal: bool,
        past_kv: object = None,
        return_kv: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, object]:
        """实际计算体（checkpoint 重算时反复调用）。"""
        if x.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"input last dim {x.shape[-1]} != block hidden_dim {self.hidden_dim}"
            )

        # ===== Self-attention sublayer =====
        # Pre-norm：先 LN，再过 attn，最后加 residual
        attn_in = self.attn_norm(x)
        attn_out = self.attention(
            attn_in,
            attention_mask=attention_mask,
            positions=positions,
            is_causal=is_causal,
            past_kv=past_kv,
            return_kv=return_kv,
        )
        if past_kv is not None or return_kv:
            attn_out, new_kv = attn_out
        x = x + attn_out

        # ===== FFN sublayer =====
        ffn_in = self.ffn_norm(x)
        ffn_out = self.ffn(ffn_in)
        x = x + ffn_out

        if past_kv is not None or return_kv:
            return x, new_kv
        return x

    def num_parameters(self, only_trainable: bool = True) -> int:
        """统计参数量（含 attn + ffn + 2 个 RMSNorm）。"""
        return sum(
            p.numel() for p in self.parameters()
            if (not only_trainable) or p.requires_grad
        )

    def extra_repr(self) -> str:
        attn_repr = type(self.attention).__name__
        return (
            f"hidden_dim={self.hidden_dim}, ffn_dim={self.ffn_dim}, "
            f"attention={attn_repr}"
        )