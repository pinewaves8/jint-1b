"""Grouped Query Attention (GQA) —— Day5 Step 4。

CLAUDE.md 锁定配置（1B 模型）：
- hidden_dim = 2048
- num_query_heads = 32
- num_kv_heads = 8  (每 4 个 query head 共享 1 个 KV head)
- head_dim = 64
- attention dropout = 0.0（预训练默认关闭）
- 启用 RoPE on Q & K
- 启用 causal mask

设计：
- **同 head 共享 K/V**：num_kv_heads = 8 比 num_query_heads = 32 少，节省 KV 显存 4x
- **kv 广播**：q 的 head 维按 group_size = num_q // num_kv 广播到 k/v 的 head 维
- **causal mask**：上三角 -inf mask（标准做法）
- **scaled dot-product**：logits = q @ k.T / sqrt(head_dim)，softmax 后 @ v

性能 / 稳定性要点：
- **fp32 softmax logits**：attention softmax 在 BF16 下精度不够，会丢尾部概率；
  算 logits 时 cast 到 fp32，softmax 后 cast 回（与 Day7 MLA 一致策略）
- **head_dim 是 head 内部维度**（不是 num_heads 维）：Q shape (B, H_q, L, D) 其中 H_q=32, D=64
- **decode 增量 KV cache**（Day7 后接线）：`past_kv=(k_cache, v_cache)` 传入时返回
  `(output, new_cache)`，cache 是 rope 后的 (B, H_kv, total_len, D_h) 未广播张量
- **不做 MLA 压缩**（Day6）：当前每个 K/V 直接来自 linear projection，KV 显存 = 2*B*H_kv*L*D
- **不做 SWA**（Day7）：当前 attention 跨整 ctx 全连接

## Day5 → Day7 演进路径
```
当前 (Day5):   GQA + RoPE + causal
Day6:          + MLA 动态压缩（low-rank K/V 投影）
Day7:          + 分层 SWA（底层局部窗口）
Day7:          + PagedAttention（KV 分块 + 闲置回收）
Day8:          + TransformerBlock 装配 + 26 层串联
```
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope import RotaryEmbedding
from .swa import (
    sliding_window_causal_mask,
    sliding_window_causal_mask_with_offset,
)


class GroupedQueryAttention(nn.Module):
    """Grouped Query Attention with RoPE and causal mask.

    Args:
        hidden_dim: input/output dim D.
        num_query_heads: number of Q heads (H_q).
        num_kv_heads: number of K/V heads (H_kv). Must divide H_q evenly.
        head_dim: per-head dimension (D_h).
        max_seq_len: max sequence length for RoPE pre-cache.
        native_ctx: native training context length (RoPE YaRN target).
        rope_theta: base theta for RoPE.
        dropout: attention dropout (0.0 for pretrain).
        bias: whether Q/K/V/O linear has bias (default False).
    """

    def __init__(
        self,
        hidden_dim: int,
        num_query_heads: int,
        num_kv_heads: int,
        head_dim: int | None = None,
        max_seq_len: int = 32768,
        native_ctx: int = 8192,
        rope_theta: float = 10000.0,
        dropout: float = 0.0,
        bias: bool = False,
        swa_window_size: int | None = None,
        rope: Optional[RotaryEmbedding] = None,
    ) -> None:
        super().__init__()
        if num_query_heads % num_kv_heads != 0:
            raise ValueError(
                f"num_query_heads ({num_query_heads}) must be divisible by "
                f"num_kv_heads ({num_kv_heads})"
            )
        if head_dim is None:
            head_dim = hidden_dim // num_query_heads

        self.hidden_dim = hidden_dim
        self.num_query_heads = num_query_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        # group_size: 每个 KV head 被多少个 Q head 共享
        self.group_size = num_query_heads // num_kv_heads
        self.dropout_p = dropout
        # SWA window size（None = 全局 attention / 纯 causal）
        self.swa_window_size = swa_window_size

        # Q projection: hidden -> num_query_heads * head_dim
        self.w_q = nn.Linear(hidden_dim, num_query_heads * head_dim, bias=bias)
        # K/V projection: hidden -> num_kv_heads * head_dim
        self.w_k = nn.Linear(hidden_dim, num_kv_heads * head_dim, bias=bias)
        self.w_v = nn.Linear(hidden_dim, num_kv_heads * head_dim, bias=bias)
        # Output projection: num_query_heads * head_dim -> hidden
        self.w_o = nn.Linear(num_query_heads * head_dim, hidden_dim, bias=bias)

        # RoPE on Q & K
        # 默认自建；传入共享实例时跨层复用同一份 cos/sin 缓存（26 层省 ~437MB 常驻显存）
        self.rope = rope if rope is not None else RotaryEmbedding(
            head_dim=head_dim,
            max_seq_len=max_seq_len,
            native_ctx=native_ctx,
            theta=rope_theta,
        )

    def forward(
        self,
        x: torch.Tensor,  # (B, L, hidden_dim)
        attention_mask: torch.Tensor | None = None,  # (B, L) — additive mask (0 / -inf)
        positions: torch.Tensor | None = None,  # (B, L) or (L,)
        is_causal: bool = True,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Forward.

        Args:
            x: (B, L, hidden_dim).
            attention_mask: optional additive mask (B, L) for padding — broadcast to (B, 1, 1, L).
                            Use -inf for masked positions, 0 for valid.
            positions: optional explicit positions for RoPE. decode 时为新 token 的
                       绝对位置（past_len..past_len+L-1）。
            is_causal: whether to apply causal mask (default True).
            past_kv: decode 增量缓存的 (k_cache, v_cache)，shape (B, H_kv, past_len, D_h)
                     （rope 后、未广播）。为 None 时做全量 forward（prefill/训练）。
            return_kv: True 时即使无 past_kv 也返回缓存（prefill-with-cache 用）。

        Returns:
            past_kv 非 None 或 return_kv=True 时返回 (output, (k_cache, v_cache))，
            否则只返回 (B, L, hidden_dim)。
            k_cache/v_cache: (B, H_kv, total_len, D_h) 未广播，可直接作为下一次 past_kv。
        """
        B, L, D = x.shape
        if D != self.hidden_dim:
            raise ValueError(
                f"input hidden dim {D} != attention hidden dim {self.hidden_dim}"
            )

        # ===== Q/K/V projection =====
        q = self.w_q(x).view(B, L, self.num_query_heads, self.head_dim).transpose(1, 2)
        # q shape: (B, H_q, L, D_h)
        k_new = self.w_k(x).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v_new = self.w_v(x).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
        # k_new, v_new shape: (B, H_kv, L, D_h)

        if past_kv is not None:
            past_k, past_v = past_kv
            past_len = past_k.shape[2]
            if past_k.shape[:2] != past_v.shape[:2] or past_k.shape[3] != past_v.shape[3]:
                raise ValueError("past_kv 的 k/v shape 不一致")
            if past_k.shape[0] != B:
                raise ValueError(
                    f"past_kv batch {past_k.shape[0]} != input batch {B}（decode 需逐样本缓存）"
                )
            if positions is None:
                positions = torch.arange(past_len, past_len + L, device=x.device)
            # RoPE 只对新 token 的 q/k_new 应用（按绝对位置）；past 的 k 缓存时已 rope。
            q, k_new = self.rope(q, k_new, positions=positions)
            k = torch.cat([past_k, k_new], dim=2)  # (B, H_kv, total_len, D_h)
            v = torch.cat([past_v, v_new], dim=2)
            total_len = past_len + L
            kv_cache: tuple[torch.Tensor, torch.Tensor] = (k, v)
        else:
            past_len = 0
            total_len = L
            # ===== RoPE on Q & K =====
            q, k = self.rope(q, k_new, positions=positions)
            v = v_new
            kv_cache = (k, v)  # (B, H_kv, L, D_h) 未广播

        # ===== KV 广播到 num_query_heads =====
        # repeat_interleave: 把 H_kv 维扩展到 H_q，每组 group_size 个共享
        k = k.repeat_interleave(self.group_size, dim=1)  # (B, H_q, total_len, D_h)
        v = v.repeat_interleave(self.group_size, dim=1)

        # ===== Scaled dot-product attention（SDPA fused kernel）=====
        # 架构不变：仍是 GQA 广播 + RoPE + SWA/causal + softmax。
        # SDPA 不物化 (B,H_q,L,L) logits —— 逐 tile 计算，softmax 内部 fp32 累加（保留精度）。
        # 代价：Q·Kᵀ 在输入 dtype（bf16）下算，比旧实现"先 upcast fp32"少一点输入精度。
        #       对 T4 是必要的：物化 (B,32,L,L) fp32 在 L=8192 时单层 ~68GB，根本跑不了。
        scale = 1.0 / math.sqrt(self.head_dim)

        attn_mask: Optional[torch.Tensor] = None
        use_causal = False
        if is_causal:
            if past_kv is not None:
                # decode：SDPA 的 is_causal=True 是简单 (L_q,L_kv) 上 j>i 掩码，
                # 不支持 q_len<kv_len 的偏移语义（L_q=1 时只会 attend 第 0 个 key）。
                # 必须显式按绝对位置重建 causal（+ window）。window=None 时
                # with_offset 退化为纯偏移 causal，全局层同样走这里。
                attn_mask = sliding_window_causal_mask_with_offset(
                    L, total_len,
                    window_size=self.swa_window_size,
                    query_offset=past_len,
                    device=x.device,
                    dtype=x.dtype,
                )
            elif self.swa_window_size is None:
                # 训练/prefill 全局层：SDPA 原生 causal（L_q==L_kv，零 mask 内存）
                use_causal = True
            else:
                # 训练/prefill SWA 层：缓存的加性 mask（含 causal + window），26 层同窗口共享
                attn_mask = sliding_window_causal_mask(
                    L, L,
                    window_size=self.swa_window_size,
                    device=x.device,
                    dtype=x.dtype,
                )
        if attention_mask is not None:
            # (B, L) → (B, 1, 1, L_kv)。显式 4D (B,1,L_q,L_kv)：
            # SDPA 对 rank-3 mask (B,L_q,L_kv) 的广播在不同后端/头数下不一致
            # （rank-3 会被当作 (B,H,L,S)，L≠H 时抛 broadcast 错误）；
            # 4D 且头维=1 与 logits (B,H,L_q,L_kv) 广播无歧义。
            pad = attention_mask[:, None, None, :]
            if past_kv is not None:
                # decode 时 attention_mask 只覆盖新 token；过去位置补 valid（0）
                pad = torch.cat([torch.zeros_like(pad), pad], dim=-1)
            if attn_mask is None:
                attn_mask = pad.expand(B, 1, L, total_len)
            else:
                attn_mask = attn_mask[None][None] + pad  # (1,1,L_q,L_kv) + (B,1,1,L_kv)

        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=use_causal,
            scale=scale,
        )  # (B, H_q, L, D_h)

        # ===== 合并 heads + output projection =====
        # (B, H_q, L, D_h) → (B, L, H_q*D_h)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, self.num_query_heads * self.head_dim)
        out = self.w_o(attn_out)

        if past_kv is not None or return_kv:
            return out, kv_cache
        return out

    def extra_repr(self) -> str:
        return (
            f"hidden_dim={self.hidden_dim}, num_query_heads={self.num_query_heads}, "
            f"num_kv_heads={self.num_kv_heads}, head_dim={self.head_dim}"
        )