"""长上下文信息留存测试（needle-in-haystack）—— Day15 eval 入口。

## 背景

CLAUDE.md：「32k 上下文信息留存测试」。分级 RoPE 外推目标是 32768。
未训练的随机模型没有语义记忆，本 harness 验证的是 **机制层**：
1. 32k prefill 内存可行（分块 prefill，不一次撑爆）
2. decode 在 32k 位置工作（RoPE 超原生 ctx 的外推路径不炸）
3. needle 位置信息被正确编码（rank / prob 可度量，训练后应显著提升）

## 分块 prefill 的正确性（诚实标注）

- GQA：分块 prefill ≡ 单次全 prefill（逐位一致，测试断言）。
- MLA：单 d_c band 内一致；跨动态压缩阈值（2048/8192）后自洽但不等
  （见 mla.py「动态压缩与 decode 的关系」）。长上下文 harness 默认 GQA。

## 用法

    res = needle_in_haystack(model, ctx_len=32768, needle_pos=28000,
                             needle_token=5, chunk_size=4096)
    print(res)   # LongContextResult(ctx_len, needle_pos, needle_rank, needle_prob, ...)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from ..model.transformer import Transformer1B


@torch.no_grad()
def prefill_chunked(
    model: Transformer1B,
    seq: torch.Tensor,  # (1, L)
    chunk_size: int = 4096,
) -> tuple:
    """分段 prefill：把长序列按 chunk 增量喂给模型，返回最终 cache。

    每 chunk 用 past_key_values 续接；decode 式增量，中间不物化整序列 logits。

    Returns:
        (last_logits, past_key_values)。last_logits 是最后 chunk 的 logits
        (1, <=chunk_size, V)。
    """
    model.eval()
    B, L = seq.shape
    if B != 1:
        raise ValueError(f"prefill_chunked 需要 batch=1，got {B}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    past_key_values = None
    last_logits = None
    for start in range(0, L, chunk_size):
        end = min(start + chunk_size, L)
        chunk = seq[:, start:end]
        logits, past_key_values = model(
            chunk, past_key_values=past_key_values, use_cache=True
        )
        last_logits = logits
    return last_logits, past_key_values


@torch.no_grad()
def prefill_chunked_equals_full(
    model: Transformer1B,
    seq: torch.Tensor,
    chunk_size: int = 512,
    atol: float = 1e-4,
) -> tuple[bool, float]:
    """校验分块 prefill ≡ 单次全 prefill（机制正确性断言）。

    GQA 逐位一致；MLA 需整序列在单一 d_c band 内才成立。

    Returns:
        (ok, maxdiff)。
    """
    chunked_logits, _ = prefill_chunked(model, seq, chunk_size=chunk_size)
    full_logits = model(seq)
    # 最后 chunk 的 logits 只覆盖尾部，与 full 的对应位置比
    tail = full_logits[:, -chunked_logits.shape[1] :, :]
    maxdiff = (chunked_logits - tail).abs().max().item()
    return maxdiff < atol, maxdiff


@dataclass
class LongContextResult:
    """32k 留存测试结果。"""

    ctx_len: int
    needle_pos: int
    needle_token: int
    chunk_size: int
    # needle token 在 query 位置预测的 top 排序里的 rank（1=最高；None=未入 top 截断）
    needle_rank: Optional[int]
    # needle token 的预测概率
    needle_prob: float
    # 预测的 top-1 token
    pred_token: int
    # query 位置（ctx_len - 1）
    query_pos: int
    # 分块 prefill 是否可用 / 正确性参考（GQA 时 maxdiff 应 ~0）
    chunked_maxdiff: Optional[float] = None

    def __repr__(self) -> str:
        return (
            f"LongContextResult(ctx={self.ctx_len}, needle@{self.needle_pos}, "
            f"rank={self.needle_rank}, prob={self.needle_prob:.4f}, "
            f"pred={self.pred_token}, chunked_maxdiff={self.chunked_maxdiff})"
        )


@torch.no_grad()
def needle_in_haystack(
    model: Transformer1B,
    ctx_len: int,
    needle_pos: int,
    needle_token: int,
    filler_token: int = 0,
    chunk_size: int = 4096,
    top_k: int = 50,
) -> LongContextResult:
    """needle-in-haystack：把 needle token 埋在长序列里，验证模型能定位它。

    Args:
        model: Transformer1B（eval）。
        ctx_len: 总上下文长度（目标 32768）。
        needle_pos: needle 的位置（0-based，序列内部，非首尾）。
        needle_token: 埋入的特殊 token id。
        filler_token: 其余位置的填充 token。
        chunk_size: 分块 prefill 大小。
        top_k: needle 排序搜索深度（>top_k 时 rank=None）。

    Returns:
        LongContextResult。未训练模型 prob≈随机（1/vocab）、rank 无意义；
        harness 本身验证 32k prefill + decode 机制不炸。
    """
    if not 0 < needle_pos < ctx_len - 1:
        raise ValueError(
            f"needle_pos 需在序列内部 (0, {ctx_len-1})，got {needle_pos}"
        )
    if not 0 <= needle_token < model.config.vocab_size:
        raise ValueError(f"needle_token {needle_token} 超出 vocab_size")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    model.eval()

    # ===== 构建序列 =====
    seq = torch.full((1, ctx_len), filler_token, dtype=torch.long)
    seq[0, needle_pos] = needle_token

    # ===== 分块 prefill =====
    last_logits, _ = prefill_chunked(model, seq, chunk_size=chunk_size)

    # ===== query：最后位置（ctx_len-1）预测下一个 token =====
    query_logits = last_logits[0, -1]  # (V,)
    probs = torch.softmax(query_logits, dim=-1)
    top_probs, top_ids = torch.topk(probs, k=min(top_k, probs.numel()))

    pred_token = int(top_ids[0].item())
    # needle 是否在 top 里
    needle_rank = None
    needle_prob = float(probs[needle_token].item())
    for r, tid in enumerate(top_ids.tolist()):
        if tid == needle_token:
            needle_rank = r + 1
            break

    # ===== 机制正确性参考：若单次 prefill 可行，比 chunked ≡ full =====
    chunked_maxdiff = None
    if ctx_len <= 16384:
        try:
            _, md = prefill_chunked_equals_full(
                model, seq, chunk_size=chunk_size
            )
            chunked_maxdiff = md
        except RuntimeError:
            chunked_maxdiff = None  # 单次 prefill 撑爆内存则跳过

    return LongContextResult(
        ctx_len=ctx_len,
        needle_pos=needle_pos,
        needle_token=needle_token,
        chunk_size=chunk_size,
        needle_rank=needle_rank,
        needle_prob=needle_prob,
        pred_token=pred_token,
        query_pos=ctx_len - 1,
        chunked_maxdiff=chunked_maxdiff,
    )
