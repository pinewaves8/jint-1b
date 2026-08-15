"""验证集困惑度（PPL）—— Day15 eval 入口。

## 设计

- prefill 全 forward（无 decode cache），对每个位置算 next-token CE，取均值后 exp。
- `chunk_size=None`：一次 forward 算整序列（内存充足时最准）。
- `chunk_size=N`：滑动窗口分段算，避免长序列一次 forward 撑爆显存。
  - 每窗口 [start, start+chunk_size+1]：预测 start..start+chunk_size-1 位置（末尾 1 个
    仅作 shift 用），窗口重叠 1 个 token，PPL 一致。
- pad token（attention_mask 标记为 0 的位置）不计入分母，`ignore_index` 过滤标签。

## 用法

    ppl = perplexity(model, input_ids, chunk_size=2048)  # float
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

from ..model.transformer import Transformer1B


@torch.no_grad()
def perplexity(
    model: Transformer1B,
    input_ids: torch.Tensor,  # (B, L)
    attention_mask: Optional[torch.Tensor] = None,  # (B, L) 1=valid 0=pad
    chunk_size: Optional[int] = None,
    ignore_index: int = -100,
) -> float:
    """序列困惑度（越小越好；随机模型 ≈ vocab_size）。

    Args:
        model: eval 模式 Transformer1B。
        input_ids: (B, L) token id。
        attention_mask: (B, L)，0 为 pad（对应位置不计入 loss）。
        chunk_size: 分段窗口大小；None = 一次全 forward。
        ignore_index: CE ignore 的标签值（默认 -100，与训练 loss 一致）。

    Returns:
        exp(mean NLL) over valid (非 pad) positions。
    """
    if input_ids.dim() != 2:
        raise ValueError(f"input_ids must be (B, L), got {input_ids.shape}")
    model.eval()
    B, L = input_ids.shape
    if L < 2:
        raise ValueError(f"序列长度至少 2 才能算 next-token PPL，got L={L}")

    total_nll = 0.0
    total_tokens = 0

    if chunk_size is None or chunk_size >= L:
        logits = model(input_ids, attention_mask=None)  # (B, L, V)
        if attention_mask is None:
            loss = _shifted_ce(logits, input_ids, ignore_index=ignore_index)
            return math.exp(loss.item())
        # 带 pad mask：逐位置 loss 后过滤 valid（非 pad、非 ignore）
        shift_logits = logits[:, :-1].reshape(-1, logits.size(-1))
        shift_labels = input_ids[:, 1:].reshape(-1)
        valid = attention_mask[:, 1:].reshape(-1)
        loss = F.cross_entropy(
            shift_logits, shift_labels, ignore_index=ignore_index, reduction="none"
        )
        mask = (shift_labels != ignore_index) & (valid.bool())
        n_valid = int(mask.sum().item())
        if n_valid == 0:
            raise ValueError("没有有效 token 可算 PPL（全部被 ignore/pad）")
        return math.exp(loss[mask].sum().item() / n_valid)

    # 分块：用模型的 KV cache 增量 prefill，每个位置都带全量左上下文 —— 逐位精确。
    # 窗口 [pos, pos+chunk_size+1)：预测 pos..pos+chunk_size-1，标签 pos+1..pos+chunk_size。
    # （直接 slice forward 会丢 chunk 首 token 的前文，PPL 是近似，不用。）
    # 关键：每窗口前把 cache 截到 [0, pos)。否则窗口边界的 token 会被喂两次 ——
    # 上一次窗口的 cache 已含它（位置 pos），再喂会按 past_len 续编到新位置，逐位不相等。
    past_key_values = None
    pos = 0
    while pos < L - 1:
        if past_key_values is not None:
            past_key_values = _trim_cache(past_key_values, keep=pos)
        end = min(pos + chunk_size + 1, L)
        seg = input_ids[:, pos:end]
        logits, past_key_values = model(
            seg, past_key_values=past_key_values, use_cache=True
        )  # (B, end-pos, V)
        shift_logits = logits[:, :-1].reshape(-1, logits.size(-1))
        shift_labels = seg[:, 1:].reshape(-1)
        if attention_mask is not None:
            # 该窗口内 valid 的预测位置（标签位置 pos+1..end）
            valid = attention_mask[:, pos + 1 : end].reshape(-1)
        else:
            valid = torch.ones_like(shift_labels)
        loss = F.cross_entropy(
            shift_logits, shift_labels, ignore_index=ignore_index, reduction="none"
        )
        mask = (shift_labels != ignore_index) & (valid.bool())
        total_nll += loss[mask].sum().item()
        total_tokens += int(mask.sum().item())
        pos += chunk_size

    if total_tokens == 0:
        raise ValueError("没有有效 token 可算 PPL（全部被 ignore/pad）")
    return math.exp(total_nll / total_tokens)


def _trim_cache(past_key_values: tuple, keep: int) -> tuple:
    """截断 KV cache 到前 keep 个 token（分块 PPL 的窗口对齐）。

    GQA：每层 `(k, v)`，k/v (B, H_kv, past_len, D_h)，截 dim 2。
    MLA：每层 latent `c`，shape (B, past_len, latent_dim)，截 dim 1。
    """
    trimmed = []
    for layer in past_key_values:
        if isinstance(layer, tuple):
            k, v = layer
            trimmed.append((k[:, :, :keep, :], v[:, :, :keep, :]))
        else:
            trimmed.append(layer[:, :keep, :])
    return tuple(trimmed)


def _shifted_ce(
    logits: torch.Tensor,  # (B, L, V)
    labels: torch.Tensor,  # (B, L)
    ignore_index: int,
) -> torch.Tensor:
    """整序列 next-token CE：预测 0..L-2，标签 1..L-1。"""
    shift_logits = logits[:, :-1].contiguous().reshape(-1, logits.size(-1))
    shift_labels = labels[:, 1:].contiguous().reshape(-1)
    return F.cross_entropy(
        shift_logits, shift_labels, ignore_index=ignore_index, reduction="mean"
    )
