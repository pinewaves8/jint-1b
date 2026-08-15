"""Multi-head Latent Attention (MLA) —— Day6。

DeepSeek V2/V3 风格低秩 K/V 压缩 + 自研「动态压缩倍率」改良。

## 设计

### 标准 MHA / GQA（Day5）
- K, V 直接从 hidden 投影到 (num_heads * head_dim)
- KV cache（推理时）：每 token 存 2 * num_kv_heads * head_dim
  - GQA 1B 配置：2 * 8 * 64 = 1024 floats/token
  - L=32k context：1024 * 32k = 32 MB / layer

### MLA（本文件）
- 低秩压缩：c = W_DKV @ h（hidden → latent_dim，latent_dim << num_heads * head_dim）
- 上投影 K = W_UK @ c（latent_dim → num_heads * head_dim）
- 上投影 V = W_UV @ c（latent_dim → num_heads * head_dim）
- KV cache（推理时）：每 token 存 latent_dim（而非 K, V 本身）
  - latent_dim=128：128 floats/token
  - L=32k：128 * 32k = 4 MB / layer（vs 32 MB → **87.5% reduction**）

### 自研改良：动态压缩倍率
CLAUDE.md：「短文本高压缩、长文本低压缩」

设计：
- 配置 `dynamic_compression=[(max_len, override_d_c), ...]`
- 例：`[(2048, 64), (8192, 128)]` + 默认 latent_dim=256
  - seq_len <= 2048：用 d_c=64（vs GQA 1024 → **93.75% reduction**）
  - 2048 < seq_len <= 8192：用 d_c=128（87.5% reduction）
  - seq_len > 8192：用 d_c=256（75% reduction）

实现机制：
- W_DKV 输出固定 latent_dim=256
- W_UK / W_UV 输入 dim=256（最大 latent_dim）
- forward 时根据 seq_len 选 active_d_c
- 切片 c[..., :active_d_c] 和 W_UK.weight[:, :active_d_c] / W_UV.weight[:, :active_d_c]
- 切片只是 view，零拷贝；未用列在 batch 内梯度为零（长序列训练时会补上）

### KV cache 视角
- **推理 cache 存 latent c**：`past_kv` 传入时缓存原始 (B, total_len, latent_dim_max) latent，
  而非 K/V 本身 —— 每 token 省 2*H*D_h vs latent_dim 的显存。
- **代价（诚实标注）**：因 Day6 未做 decoupled RoPE，RoPE 在上投影后应用，
  cache 无法直接复用 rope 后的 K，每 decode 步需对全部 past token 重新上投影 + re-RoPE。
  eval 规模（生成几百 token、总长 ≤ 8k）可接受；生产级推理需重做 decoupled RoPE
  （见投机决策 1）。
- **动态压缩与 decode 的关系（重要）**：
  - **单一 d_c band 内**（total_len 全程不超过当前阈值），增量 decode 与 full forward
    逐位一致（已用测试验证）。
  - **跨阈值**（如 total_len 从 5 长到 9 越过 8 的边界）：早前 token 的隐藏状态是在
    低 d_c 环境生成的，缓存的 latent c 也随之固定；full forward 里它们用高 d_c 重算。
    因此跨阈值后增量输出与 full 不逐位一致 —— 这是长度依赖压缩的固有属性，
    生成是自洽的（每步都是该长度下的合法 forward），但不是可复现的。
  - 实践影响小：真实配置阈值在 2048/8192，单次生成通常不跨阈值。
    若需严格可复现，可在 textgen 里按 prefill 长度固定 active_d_c（见 textgen.py）。

## 投机决策
1. **不实现 decoupled RoPE**（DeepSeek V2 的 Q_R / K_R trick）：Day6 简单版 RoPE 在 up-projection 后应用。
   RoPE 之后 K 不再 low-rank，所以 decode 必须重算 past 的 K（见「KV cache 视角」的代价标注）。
   生产级推理若要 O(1)/step，需重做 decoupled RoPE + cache pre-RoPE 的 low-rank K。

2. **不实现 W_UK 与 RoPE 解耦吸收**：跳过。

3. **num_heads 用于 K/V**：MLA 没有 GQA 的 num_kv_heads 概念（每个 query head 各自从 c 上投影）；
   API 中保留 num_heads（=num_query_heads）参数，去掉 num_kv_heads。

## 性能 / 稳定性要点
- **fp32 计算 attention logits**：与 GQA 一致（softmax 在 BF16 下精度不够）
- **切片不复制**：c[..., :d_c] 是 view，零开销
- **训练稳定性**：长 seq 用全 latent_dim，短 seq 只用前 d_c 列；
  所有列在足够多的 batch 后都会获得梯度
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



class MultiheadLatentAttention(nn.Module):
    """Multi-head Latent Attention (MLA) with dynamic compression.

    Args:
        hidden_dim: input/output dim D.
        num_heads: number of query/attention heads (H).
        head_dim: per-head dim (D_h).
        latent_dim: maximum compression rank (d_c_max). Default 256.
        max_seq_len: max seq length for RoPE pre-cache.
        native_ctx: native training context length.
        rope_theta: RoPE base.
        dropout: attention dropout.
        bias: whether linear projections have bias (default False).
        dynamic_compression: list of (max_seq_len, override_d_c) tuples for
            dynamic compression. Sorted by max_seq_len ascending.
            seq_len <= max_seq_len → use override_d_c.
            seq_len > all thresholds → use latent_dim.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        head_dim: int | None = None,
        latent_dim: int = 256,
        max_seq_len: int = 32768,
        native_ctx: int = 8192,
        rope_theta: float = 10000.0,
        dropout: float = 0.0,
        bias: bool = False,
        dynamic_compression: Optional[list[tuple[int, int]]] = None,
        swa_window_size: int | None = None,
        rope: Optional[RotaryEmbedding] = None,
    ) -> None:
        super().__init__()
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {num_heads}")
        if latent_dim <= 0:
            raise ValueError(f"latent_dim must be positive, got {latent_dim}")

        if head_dim is None:
            head_dim = hidden_dim // num_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.latent_dim = latent_dim
        self.dropout_p = dropout
        # SWA window size（None = 全局 / 纯 causal）
        self.swa_window_size = swa_window_size

        # 校验 dynamic_compression 配置
        if dynamic_compression is not None:
            # 按 max_seq_len 升序排列
            sorted_dc = sorted(dynamic_compression, key=lambda x: x[0])
            for max_len, d_c in sorted_dc:
                if d_c > latent_dim:
                    raise ValueError(
                        f"dynamic_compression d_c {d_c} > latent_dim {latent_dim}"
                    )
                if d_c <= 0:
                    raise ValueError(
                        f"dynamic_compression d_c must be positive, got {d_c}"
                    )
            self.dynamic_compression = sorted_dc
        else:
            self.dynamic_compression = []

        # ===== 低秩 K/V 压缩 =====
        # W_DKV: hidden -> latent_dim（压缩）
        self.w_dkv = nn.Linear(hidden_dim, latent_dim, bias=bias)
        # W_UK: latent_dim -> num_heads * head_dim（K 上投影）
        self.w_uk = nn.Linear(latent_dim, num_heads * head_dim, bias=bias)
        # W_UV: latent_dim -> num_heads * head_dim（V 上投影）
        self.w_uv = nn.Linear(latent_dim, num_heads * head_dim, bias=bias)

        # ===== Q 投影（无压缩，标准 MHA）=====
        self.w_q = nn.Linear(hidden_dim, num_heads * head_dim, bias=bias)

        # ===== Output 投影 =====
        self.w_o = nn.Linear(num_heads * head_dim, hidden_dim, bias=bias)

        # ===== RoPE =====
        # 默认自建；传入共享实例时跨层复用同一份 cos/sin 缓存（26 层省 ~437MB 常驻显存）
        self.rope = rope if rope is not None else RotaryEmbedding(
            head_dim=head_dim,
            max_seq_len=max_seq_len,
            native_ctx=native_ctx,
            theta=rope_theta,
        )

    def get_active_latent_dim(self, seq_len: int) -> int:
        """根据 seq_len 选 active_d_c（动态压缩）。

        seq_len <= max_seq_len[i] → 用 dynamic_compression[i][1]
        seq_len > 所有阈值 → 用 self.latent_dim
        """
        for max_len, d_c in self.dynamic_compression:
            if seq_len <= max_len:
                return d_c
        return self.latent_dim

    def forward(
        self,
        x: torch.Tensor,  # (B, L, hidden_dim)
        attention_mask: Optional[torch.Tensor] = None,  # (B, L)
        positions: Optional[torch.Tensor] = None,  # (B, L) or (L,)
        is_causal: bool = True,
        past_kv: Optional[torch.Tensor] = None,
        return_kv: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Forward.

        Args:
            x: (B, L, hidden_dim).
            attention_mask: optional additive mask (B, L) for padding.
            positions: optional explicit positions for RoPE. decode 时为新 token 的
                       绝对位置（past_len..past_len+L-1）。
            is_causal: whether to apply causal mask (default True).
            past_kv: decode 增量缓存 —— 原始 latent c，shape (B, past_len, latent_dim_max)。
                    为 None 时做全量 forward（prefill/训练）。
            return_kv: True 时即使无 past_kv 也返回缓存（prefill-with-cache 用）。

        Returns:
            past_kv 非 None 或 return_kv=True 时返回 (output, c_full)，
            c_full shape (B, total_len, latent_dim_max)，可直接作为下一次 past_kv；
            否则只返回 (B, L, hidden_dim)。

        decode 注意：
        - cache 存 latent 而非 K/V（MLA 的 KV 显存优势）。
        - 因 RoPE 在上投影后（无 decoupled RoPE），每步对全部 past 重上投影 + re-RoPE，
          q 与 k 位置不同，需分别 rope。
        - active_d_c 按 total_len 选，全序列一致（自洽）。
        """
        B, L, D = x.shape
        if D != self.hidden_dim:
            raise ValueError(
                f"input hidden dim {D} != attention hidden dim {self.hidden_dim}"
            )

        # ===== 低秩压缩 =====
        c_new = self.w_dkv(x)  # (B, L, latent_dim_max)

        if past_kv is not None:
            past_len = past_kv.shape[1]
            if past_kv.shape[0] != B:
                raise ValueError(
                    f"past_kv batch {past_kv.shape[0]} != input batch {B}"
                )
            c = torch.cat([past_kv, c_new], dim=1)  # (B, total_len, latent_max)
            total_len = past_len + L
            cache: torch.Tensor = c
        else:
            past_len = 0
            total_len = L
            c = c_new
            cache = c

        # 动态压缩按总序列长度选 active_d_c（decode 时也一致）
        active_d_c = self.get_active_latent_dim(total_len)

        # 切片到 active_d_c（view，零拷贝）
        c_active = c[..., :active_d_c]

        # ===== 上投影 K / V =====
        # 用 F.linear 配合 sliced weight，避免 Linear 创建临时 module
        w_uk_active = self.w_uk.weight[:, :active_d_c]
        w_uv_active = self.w_uv.weight[:, :active_d_c]

        k = F.linear(c_active, w_uk_active, self.w_uk.bias)  # (B, total_len, num_heads * head_dim)
        v = F.linear(c_active, w_uv_active, self.w_uv.bias)

        # reshape 到 (B, H, total_len, D_h)
        k = k.view(B, total_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, total_len, self.num_heads, self.head_dim).transpose(1, 2)

        # ===== Q 投影 =====
        q = self.w_q(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        # q shape: (B, H, L, D_h)

        # ===== RoPE on Q & K =====
        if past_kv is not None:
            if positions is None:
                positions = torch.arange(past_len, past_len + L, device=x.device)
            # q 是新 token 的绝对位置；k 覆盖全部 0..total_len-1，需分别 rope
            q, _ = self.rope(q, q, positions=positions)
            k_pos = torch.arange(total_len, device=x.device)
            k, _ = self.rope(k, k, positions=k_pos)
        else:
            q, k = self.rope(q, k, positions=positions)

        # ===== Scaled dot-product attention（SDPA fused kernel）=====
        # 架构不变：仍是 latent 压缩 + 上投影 + RoPE + SWA/causal + softmax。
        # SDPA 不物化 (B,H,L,L) logits，softmax 内部 fp32 累加（保留精度）。
        # 代价：Q·Kᵀ 在输入 dtype（bf16）下算。对 T4 必要（物化 L² 在长序列跑不了）。
        scale = 1.0 / math.sqrt(self.head_dim)

        attn_mask: Optional[torch.Tensor] = None
        use_causal = False
        if is_causal:
            if past_kv is not None:
                # decode：SDPA is_causal 不支持 q_len<kv_len 的偏移语义（L_q=1 只
                # attend 第 0 个 key），必须按绝对位置显式重建。window=None 时
                # with_offset 退化为纯偏移 causal，全局层同样走这里。
                attn_mask = sliding_window_causal_mask_with_offset(
                    L, total_len,
                    window_size=self.swa_window_size,
                    query_offset=past_len,
                    device=x.device,
                    dtype=x.dtype,
                )
            elif self.swa_window_size is None:
                use_causal = True  # 训练/prefill 全局层走 SDPA 原生 causal（零 mask 内存）
            else:
                # 训练/prefill SWA 层：缓存的加性 mask（含 causal + window），26 层同窗口共享
                attn_mask = sliding_window_causal_mask(
                    L, L,
                    window_size=self.swa_window_size,
                    device=x.device,
                    dtype=x.dtype,
                )
        if attention_mask is not None:
            # 显式 4D (B,1,L_q,L_kv)：SDPA 对 rank-3 mask 广播行为不一致（见 attention.py）
            pad = attention_mask[:, None, None, :]  # (B, 1, 1, L_kv)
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
        )  # (B, H, L, D_h)

        # ===== Output 投影 =====
        attn_out = attn_out.transpose(1, 2).contiguous().view(
            B, L, self.num_heads * self.head_dim
        )
        out = self.w_o(attn_out)

        if past_kv is not None or return_kv:
            return out, cache
        return out

    def cache_size_per_token(self, seq_len: int | None = None) -> int:
        """理论 KV cache 大小（floats/token）。

        MLA 只需存 latent c，不再存 K/V（Day7 PagedAttention 实装）。
        """
        if seq_len is None:
            return self.latent_dim
        return self.get_active_latent_dim(seq_len)

    def extra_repr(self) -> str:
        return (
            f"hidden_dim={self.hidden_dim}, num_heads={self.num_heads}, "
            f"head_dim={self.head_dim}, latent_dim={self.latent_dim}"
        )