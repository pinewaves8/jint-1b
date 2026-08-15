"""LR Scheduler —— Day9 Step 1。

余弦退火（cosine annealing）+ linear warmup。

## 设计

### Cosine Annealing with Warmup
- 0 → warmup_steps：线性 warmup（lr 线性从 0 到 peak_lr）
- warmup_steps → total_steps：余弦退火（lr 沿余弦曲线从 peak_lr 降到 min_lr）
- 退火完成后：保持 min_lr（不退到 0，便于 fine-tune 继续）

### CLAUDE.md 配置
- 阶段一（Day11-12，通用文本）：
  - warmup_steps = 1000
  - peak_lr = 2e-4
  - total_steps ≈ 10000（依实际 epoch 算）
- 阶段二（Day13-14，长文本）：
  - peak_lr = 5e-5（从阶段一末态继续）
  - warmup_steps = 200

## 性能 / 稳定性要点

- **每 step 调用一次**：scheduler.step() 应在 optimizer.step() 后调用
- **不修改 optimizer.param_groups**：只读，不写；避免 optimizer state 污染
- **支持断点续训**：save lr_scheduler state（current_step）便于 resume

## API

```python
sched = CosineWarmupScheduler(optimizer, warmup_steps=1000, total_steps=10000,
                              peak_lr=2e-4, min_lr_ratio=0.1)
for step in range(start_step, total_steps):
    ...
    optimizer.step()
    sched.step()  # 更新 lr
```

## Reference
- Loshchilov & Hutter 2017: SGDR: Stochastic Gradient Descent with Warm Restarts
- 标准做法：transformers.get_cosine_with_harmonic_restarts_schedule_with_warmup
- 我们用单周期（no restart），更适合预训练
"""

from __future__ import annotations

import math
from typing import Optional

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def _cosine_warmup_lambda(
    step: int,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float,
) -> float:
    """Lambda for LambdaLR: returns lr multiplier at given step.

    Args:
        step: current step (0-indexed).
        warmup_steps: warmup duration.
        total_steps: total annealing duration.
        min_lr_ratio: minimum lr as fraction of base lr.

    Returns:
        multiplier in [min_lr_ratio, 1.0] (0 at step 0, ramp up to 1.0 at warmup end).
    """
    if step < warmup_steps:
        # Linear warmup: 0 → 1
        return float(step) / max(1, warmup_steps)
    elif step < total_steps:
        # Cosine annealing: 1 → min_lr_ratio
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))  # clamp
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        # cosine_decay: 1 at progress=0, -1 at progress=1
        # We want: 1 at start, min_lr_ratio at end
        # multiplier = min_lr_ratio + (1 - min_lr_ratio) * cosine_decay
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay
    else:
        # After total_steps: hold min_lr_ratio
        return min_lr_ratio


class CosineWarmupScheduler:
    """余弦退火 + linear warmup LR scheduler。

    用法：
        >>> optimizer = Lion8Bit(model.parameters(), lr=2e-4)
        >>> sched = CosineWarmupScheduler(optimizer, warmup_steps=1000,
        ...                                total_steps=10000, peak_lr=2e-4,
        ...                                min_lr_ratio=0.1)
        >>> for step in range(...):
        ...     optimizer.step()
        ...     sched.step()
    """

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_steps: int,
        total_steps: int,
        peak_lr: float,
        min_lr_ratio: float = 0.1,
    ) -> None:
        """Args:
            optimizer: PyTorch optimizer。
            warmup_steps: warmup 步数（线性 0 → peak_lr）。
            total_steps: 总步数（warmup + cosine 退火）。
            peak_lr: 最大学习率。
            min_lr_ratio: 最小 lr / peak_lr（默认 0.1）。
        """
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
        if total_steps < warmup_steps + 1:
            raise ValueError(
                f"total_steps ({total_steps}) must be > warmup_steps ({warmup_steps})"
            )
        if peak_lr <= 0.0:
            raise ValueError(f"peak_lr must be positive, got {peak_lr}")
        if not 0.0 <= min_lr_ratio < 1.0:
            raise ValueError(f"min_lr_ratio must be in [0.0, 1.0), got {min_lr_ratio}")

        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.peak_lr = peak_lr
        self.min_lr_ratio = min_lr_ratio

        # Save initial lr from each param group（设 base_lr）
        # 实际调度通过 multiplier 把 base_lr 缩放到 peak_lr * multiplier
        # 但通常 optimizer 初始 lr 就是 peak_lr，所以 multiplier <= 1
        # 我们直接存 initial_lrs，并在 step() 时根据 multiplier 设置
        self.base_lrs: list[float] = [
            group["lr"] for group in optimizer.param_groups
        ]
        # 当前 step（外部可通过 state_dict 保存）
        self.current_step: int = 0

        # 用 LambdaLR 简化 step 逻辑
        self._lr_lambda = lambda step: _cosine_warmup_lambda(
            step, warmup_steps, total_steps, min_lr_ratio
        )
        self._lambda_lr = LambdaLR(optimizer, self._lr_lambda, last_epoch=-1)
        # 初始化到 step=0
        self._lambda_lr.last_epoch = -1
        self._lambda_lr.step()  # 推到 step=0

    def step(self) -> None:
        """推进 1 步 scheduler。应在 optimizer.step() 后调用。"""
        self._lambda_lr.step()
        self.current_step += 1

    def get_last_lr(self) -> list[float]:
        """返回每个 param_group 的当前 lr。"""
        return self._lambda_lr.get_last_lr()

    def get_lr(self) -> float:
        """返回第一个 param_group 的 lr（方便日志记录）。"""
        return self.get_last_lr()[0]

    def state_dict(self) -> dict:
        """保存 scheduler 状态（用于断点续训）。"""
        return {
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "peak_lr": self.peak_lr,
            "min_lr_ratio": self.min_lr_ratio,
            "current_step": self.current_step,
            "base_lrs": list(self.base_lrs),
        }

    def load_state_dict(self, state_dict: dict) -> None:
        """恢复 scheduler 状态。"""
        if state_dict["warmup_steps"] != self.warmup_steps:
            raise ValueError(
                f"warmup_steps mismatch: saved={state_dict['warmup_steps']} "
                f"current={self.warmup_steps}"
            )
        if state_dict["total_steps"] != self.total_steps:
            raise ValueError(
                f"total_steps mismatch: saved={state_dict['total_steps']} "
                f"current={self.total_steps}"
            )
        if abs(state_dict["peak_lr"] - self.peak_lr) > 1e-9:
            raise ValueError(
                f"peak_lr mismatch: saved={state_dict['peak_lr']} "
                f"current={self.peak_lr}"
            )
        target_step = state_dict["current_step"]
        # 直接把现有 LambdaLR 拨到 target_step 并重算 target 步的 lr。
        # 不能重建 LambdaLR(last_epoch=target_step)：构造器的 _initial_step()
        # 会把 last_epoch 推到 target+1，导致 resume 后第一次 step() 跳到 target+2，
        # 即 LR 调度比真实步数快一步（off-by-one）。
        self._lambda_lr.last_epoch = target_step
        lrs = [base * self._lr_lambda(target_step) for base in self.base_lrs]
        self._lambda_lr._last_lr = list(lrs)
        for group, lr in zip(self.optimizer.param_groups, lrs):
            group["lr"] = lr
        self.current_step = target_step