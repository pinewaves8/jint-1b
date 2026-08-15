"""嵌入层权重衰减解耦 —— Day9 Step 2 自研改良。

CLAUDE.md：「嵌入层权重衰减解耦」

## Why

### 标准 AdamW / Lion 做法
所有参数共享一个 weight_decay（如 0.1）。但实际训练中发现：

- **embedding 矩阵**（vocab_size × hidden_dim）参数量大但语义稀疏
  → weight_decay 会让罕见 token 的 embedding 持续 shrink，导致罕见词预测质量下降
- **LayerNorm / RMSNorm 的 weight**（gamma）参数量小但语义关键
  → weight_decay 会让 norm 的 scale 系数漂移，影响训练稳定性
- **bias 参数**：bias 通常很小，weight_decay 影响不大但意义也不明确
  → 经验上也不参与 weight decay

### 自研改良
按参数类型分组，**只有大 Linear（attn / ffn 的 weight）参与 weight_decay**，
其他参数（embedding / norm / bias）用 wd=0。

## 设计

```python
param_groups = split_param_groups(model, weight_decay=0.1)
# 返回：
# [
#   {"params": [attn.q.weight, attn.k.weight, ..., ffn.w_gate_up.weight, ...], "weight_decay": 0.1},
#   {"params": [embed_tokens.weight, attn_norm.weight, ffn_norm.weight, ..., lm_head.weight], "weight_decay": 0.0},
# ]
optimizer = Lion8Bit(param_groups, lr=2e-4)
```

## 判定规则（默认）

| 参数名包含 | weight_decay |
|---|---|
| `embed_tokens.weight` | 0.0 |
| `lm_head.weight`（可选，**speculative decision**：默认 0.0） | 0.0 |
| `*.norm.weight`（attn_norm / ffn_norm / final_norm） | 0.0 |
| `*.bias` | 0.0 |
| 其他（attn.q/k/v/o.weight, ffn.w_gate_up.weight, ffn.w_down.weight） | weight_decay |

可通过 `custom_no_decay_names` 自定义。

## 性能 / 稳定性要点

- **不动参数顺序**：只分组，不重排
- **requires_grad=False 参数跳过**：冻结参数不进 optimizer
- **与 Lion / AdamW 兼容**：直接产生标准 PyTorch param_group 格式
- **不传 name 的子模块也支持**：用参数名匹配（依赖 PyTorch nn.Module 自动命名）

## Reference
- BERT 论文：embedding layer 不参与 weight decay
- GPT-2 / GPT-3 代码：bias 和 LayerNorm gamma 不参与 weight decay
- nanoGPT (Andrej Karpathy)：参考实现
"""

from __future__ import annotations

import re
from typing import Iterable, Optional

import torch
import torch.nn as nn


# 默认：这些名称的参数不参与 weight decay
# 注意：Transformer1B 中 norm 子模块命名为 attn_norm / ffn_norm / final_norm
# 所以同时支持 `attn_norm.weight`（裸 norm）和 `blocks.0.attn_norm.weight`（嵌套）
DEFAULT_NO_DECAY_PATTERNS = (
    r"\.bias$",
    # 匹配以 norm 结尾的 .weight：attn_norm.weight / ffn_norm.weight / final_norm.weight /
    # blocks.0.attn_norm.weight / any.norm.weight（前面是 . 或 _ 或直接开头）
    r"(?:^|[._])norm\.weight$",
    r"\.embed_tokens\.weight$",
    r"^embed_tokens\.weight$",
    r"\.lm_head\.weight$",
    r"^lm_head\.weight$",
)


def _get_param_name(model: nn.Module, param: nn.Tensor) -> str:
    """获取参数在 model 中的完整名称（如 'blocks.5.ffn.w_gate_up.weight'）。"""
    for name, p in model.named_parameters():
        if p is param:
            return name
    # 找不到就返回空字符串（不会匹配任何 no-decay 模式）
    return ""


def _match_no_decay(
    name: str,
    patterns: tuple[str, ...],
) -> bool:
    """检查 name 是否匹配任意 no-decay 正则。"""
    for pat in patterns:
        if re.search(pat, name):
            return True
    return False


def split_param_groups(
    model: nn.Module,
    weight_decay: float,
    custom_no_decay_names: Optional[Iterable[str]] = None,
) -> list[dict]:
    """把 model 参数分成 decay / no_decay 两组。

    Args:
        model: PyTorch nn.Module。
        weight_decay: 主 weight_decay 值（用于 attn / ffn weights）。
        custom_no_decay_names: 额外的「不参与 weight decay」参数名 substring 列表。
                              任一 substring 出现在参数名中即归为 no_decay。

    Returns:
        list of param_group dict，可直接传给 torch.optim / 自定义 optimizer。

    Usage:
        >>> param_groups = split_param_groups(model, weight_decay=0.1)
        >>> optimizer = Lion8Bit(param_groups, lr=2e-4)
    """
    if weight_decay < 0.0:
        raise ValueError(f"weight_decay must be >= 0, got {weight_decay}")

    patterns = list(DEFAULT_NO_DECAY_PATTERNS)
    if custom_no_decay_names:
        for name in custom_no_decay_names:
            # 转义 regex 元字符后作为 substring 匹配
            patterns.append(re.escape(name))

    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if _match_no_decay(name, tuple(patterns)):
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


def get_param_groups_summary(model: nn.Module) -> dict[str, int]:
    """统计模型参数分类（debug 用）。"""
    summary = {
        "embed": 0,
        "norm": 0,
        "bias": 0,
        "lm_head": 0,
        "other": 0,
        "frozen": 0,
    }
    for name, p in model.named_parameters():
        if not p.requires_grad:
            summary["frozen"] += p.numel()
        elif "embed_tokens" in name:
            summary["embed"] += p.numel()
        elif "lm_head" in name:
            summary["lm_head"] += p.numel()
        elif name.endswith(".bias"):
            summary["bias"] += p.numel()
        elif name.endswith("norm.weight") or name.endswith(".norm.weight"):
            summary["norm"] += p.numel()
        else:
            summary["other"] += p.numel()
    return summary