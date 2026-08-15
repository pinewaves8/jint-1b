"""自适应 Dropout —— Day9 Step 2 自研改良。

CLAUDE.md：「自适应 dropout（前期高、后期低）」

## Why

### 标准做法
dropout 是固定常量（典型 0.1）。但预训练 1B 模型观察：

- **前期（warmup + early stage）**：模型几乎随机，dropout 高（0.2）
  → 强制模型从零学通用特征，避免依赖特定激活
  → 缓解 overfit 到早期 batch 的噪声
- **后期（late stage）**：模型已收敛到好的表示，dropout 低（0.05）
  → 减少信息损失，最大化利用学到的特征
  → 避免后期震荡

### 自研改良
**schedule-driven dropout**：训练循环按当前 step 推进 dropout rate，
sched 曲线（典型：cosine，与 lr 同周期）控制 dropout 从高降到低。

## 设计

### AdaptiveDropout 类
```python
dropout = AdaptiveDropout(base_dropout=0.1)
# 训练循环：
for step in range(total_steps):
    p = dropout_schedule(step)  # 返回当前 dropout（0.2 → 0.05）
    dropout.set_dropout(p)
    ...
    out = dropout(x)
```

### DropoutSchedule
内置两个 schedule：
- `cosine_dropout_schedule`：cosine 曲线（与 LR 同周期），base → end
- `linear_dropout_schedule`：线性（base → end）
- 也可自定义（传 callable）

### 与 nn.Dropout 的区别
- `nn.Dropout(p)`：p 是构造时常量；要改 p 必须重建
- `AdaptiveDropout`：p 是动态；训练循环每 step 可调
- 输出形状、训练/eval 行为完全一致

## 性能 / 稳定性要点

- **状态机**：必须用 `set_dropout(p)` 而非重建（保持训练模式）
- **eval 模式**：set_dropout 无效，行为同 nn.Dropout(p=0)
- **可注入到任何子模块**：替换 model.attn_dropout = AdaptiveDropout(...) 即可
- **支持 inplace 替换**：与 nn.Dropout API 完全一致，model 代码不用改

## Reference
- cosine dropout schedule 思想借鉴自 Mixout / LayerDrop 的渐进正则化
- 实际工程经验：长训练（>50k steps）前期 dropout 高有助于避开局部最优
"""

from __future__ import annotations

import math
from typing import Callable, Union

import torch
import torch.nn as nn


def cosine_dropout_schedule(
    step: int,
    warmup_steps: int,
    total_steps: int,
    base_dropout: float,
    end_dropout: float,
) -> float:
    """Cosine dropout schedule（前高后低）。

    Args:
        step: 当前 step。
        warmup_steps: warmup 阶段步数（dropout 保持 base_dropout）。
        total_steps: 总步数（dropout 退火到 end_dropout）。
        base_dropout: 起始 dropout rate（前期高）。
        end_dropout: 终止 dropout rate（后期低）。

    Returns:
        当前 step 的 dropout rate。
    """
    if base_dropout < end_dropout:
        raise ValueError(
            f"base_dropout ({base_dropout}) should be >= end_dropout ({end_dropout})"
        )
    if step < warmup_steps:
        return base_dropout
    elif step < total_steps:
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        # cosine_factor: 1 at progress=0, -1 at progress=1
        # we want: base at start, end at finish
        # interp: end + (base - end) * cosine_factor
        return end_dropout + (base_dropout - end_dropout) * cosine_factor
    else:
        return end_dropout


def linear_dropout_schedule(
    step: int,
    warmup_steps: int,
    total_steps: int,
    base_dropout: float,
    end_dropout: float,
) -> float:
    """线性 dropout schedule（前高后低）。"""
    if base_dropout < end_dropout:
        raise ValueError(
            f"base_dropout ({base_dropout}) should be >= end_dropout ({end_dropout})"
        )
    if step < warmup_steps:
        return base_dropout
    elif step < total_steps:
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return base_dropout + (end_dropout - base_dropout) * progress
    else:
        return end_dropout


ScheduleFn = Callable[[int], float]


class AdaptiveDropout(nn.Module):
    """自适应 Dropout，dropout rate 外部可调。

    用法：
        >>> drop = AdaptiveDropout(base_dropout=0.1)
        >>> x = torch.randn(2, 3)
        >>> drop.set_dropout(0.2)  # 动态调整
        >>> out = drop(x)
    """

    def __init__(
        self,
        base_dropout: float = 0.1,
        end_dropout: float = 0.05,
        inplace: bool = False,
    ) -> None:
        """Args:
            base_dropout: 起始 dropout（前期高）。
            end_dropout: 终止 dropout（后期低）。
            inplace: 是否 inplace dropout（节省内存）。
        """
        super().__init__()
        if not 0.0 <= base_dropout <= 1.0:
            raise ValueError(f"base_dropout must be in [0, 1], got {base_dropout}")
        if not 0.0 <= end_dropout <= 1.0:
            raise ValueError(f"end_dropout must be in [0, 1], got {end_dropout}")

        self.base_dropout = base_dropout
        self.end_dropout = end_dropout
        self._current_dropout = base_dropout
        self.inplace = inplace

    def set_dropout(self, p: float) -> None:
        """设置当前 dropout rate（训练循环每 step 调用）。"""
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p}")
        self._current_dropout = p

    def get_dropout(self) -> float:
        """返回当前 dropout rate。"""
        return self._current_dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self._current_dropout > 0.0:
            return torch.nn.functional.dropout(
                x, p=self._current_dropout, training=True, inplace=self.inplace
            )
        return x

    def extra_repr(self) -> str:
        return (
            f"current_dropout={self._current_dropout}, "
            f"base={self.base_dropout}, end={self.end_dropout}"
        )


def attach_dropout_schedule(
    model: nn.Module,
    schedule_fn: ScheduleFn,
    dropout_attr_name: str = "dropout",
) -> ScheduleFn:
    """给 model 上所有 `attr_name` 是 AdaptiveDropout 的子模块绑定 schedule。

    返回的 wrapper：每 step 调用 `schedule_fn(step)` 并 set 到所有匹配子模块。

    用法：
        >>> sched = attach_dropout_schedule(model, lambda s: cosine_dropout_schedule(s, 1000, 10000, 0.2, 0.05))
        >>> for step in ...:
        ...     sched(step)
    """
    adaptives: list[AdaptiveDropout] = []

    def _collect(_module):
        for m in _module.modules():
            if isinstance(m, AdaptiveDropout):
                adaptives.append(m)

    _collect(model)

    def wrapper(step: int) -> float:
        p = schedule_fn(step)
        for ad in adaptives:
            ad.set_dropout(p)
        return p

    return wrapper


# 便捷构造
def make_cosine_dropout_schedule(
    warmup_steps: int,
    total_steps: int,
    base_dropout: float,
    end_dropout: float,
) -> ScheduleFn:
    """返回 cosine dropout schedule 函数。"""
    return lambda step: cosine_dropout_schedule(
        step, warmup_steps, total_steps, base_dropout, end_dropout
    )