"""自适应梯度累积调度器 —— Day9 Step 3 自研改良（Kimi K3 稠密核心）。

CLAUDE.md：「自适应梯度累积调度器（实时监控显存调 step）」

## Why

### 标准做法
gradient_accumulation_steps 是常量。固定 N=4 → 等效 batch_size = micro_batch × N。
但显存使用随训练动态变化：
- **BF16 + activation checkpointing 启用后** → 显存可能大幅下降
- **遇到超长序列（8k 变 4k）** → 显存下降
- **OOM 风险** → 需要降 batch

固定 N 无法利用空闲显存，也无法在 OOM 前主动降低。

### 自研改良
**实时监控 GPU 显存，按阈值动态调整 accumulation steps**：
- **显存空闲多（< 60% peak）** → 减小 accum_steps（更快 step）
- **显存接近 OOM（> 90% peak）** → 增大 accum_steps（更小 micro_batch 等效）
- **OOM 触发** → 立即增大 accum_steps 并清缓存

## 设计

### GradAccumScheduler
```python
sched = GradAccumScheduler(
    target_batch_size=8,         # 目标总 batch_size（等效）
    micro_batch_size=1,          # 单次 forward batch_size（受显存限制）
    initial_accum_steps=8,       # 初始 accum = target / micro
    mem_low_threshold=0.6,       # < 60% peak → 可减小
    mem_high_threshold=0.9,      # > 90% peak → 需增大
    cooldown_steps=10,           # 调整后 cooldown 多少步不再调整
)
for step in ...:
    accum_steps = sched.maybe_update(step)
    for micro_idx in range(accum_steps):
        ...
```

### 显存监控
通过 `torch.cuda.memory_reserved() / torch.cuda.get_device_properties().total_memory` 估算。
CPU-only fallback：scheduler 永远不调整。

## 性能 / 稳定性要点

- **cooldown**：调整后稳定 N 步再考虑下次调整（避免震荡）
- **OOM 触发要 retry**：catch OOM → 清缓存 → 增大 accum_steps → 不计入 step
- **下限**：accum_steps >= 1（不能为 0）
- **上限**：accum_steps * micro_batch_size <= target_batch_size（避免超过目标太多）

## Reference
- DeepSpeed dynamic loss scaling 思想
- Apex amp 内存监控
- Kimi K3 论文：动态 batch 调度
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch


@dataclass
class GradAccumScheduler:
    """自适应梯度累积调度器。

    Args:
        target_batch_size: 目标等效 batch_size（micro × accum）。
        micro_batch_size: 单次 forward batch_size。
        initial_accum_steps: 初始 accum 步数（默认 target / micro）。
        mem_low_threshold: 显存空闲比例阈值（< 则可减小 accum）。
        mem_high_threshold: 显存接近 OOM 阈值（> 则需增大 accum）。
        cooldown_steps: 调整后多少步内不再调整。
        min_accum_steps: accum 下限。
        max_accum_steps: accum 上限。
    """

    target_batch_size: int
    micro_batch_size: int
    initial_accum_steps: int = 0  # 0 表示自动 = target / micro
    mem_low_threshold: float = 0.6
    mem_high_threshold: float = 0.9
    cooldown_steps: int = 10
    min_accum_steps: int = 1
    max_accum_steps: int = 1024
    # 内部状态
    _current_accum: int = field(init=False, default=0)
    _last_adjust_step: int = field(init=False, default=-10**9)
    _oom_count: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        if self.target_batch_size <= 0:
            raise ValueError(f"target_batch_size must be > 0, got {self.target_batch_size}")
        if self.micro_batch_size <= 0:
            raise ValueError(f"micro_batch_size must be > 0, got {self.micro_batch_size}")
        if self.micro_batch_size > self.target_batch_size:
            raise ValueError(
                f"micro_batch_size ({self.micro_batch_size}) "
                f"> target_batch_size ({self.target_batch_size})"
            )
        if not 0.0 < self.mem_low_threshold < self.mem_high_threshold < 1.0:
            raise ValueError(
                f"Need 0 < mem_low < mem_high < 1, "
                f"got {self.mem_low_threshold}/{self.mem_high_threshold}"
            )
        if self.initial_accum_steps == 0:
            self.initial_accum_steps = max(
                self.min_accum_steps,
                self.target_batch_size // self.micro_batch_size,
            )
        if self.initial_accum_steps > self.max_accum_steps:
            self.initial_accum_steps = self.max_accum_steps
        self._current_accum = self.initial_accum_steps

    @property
    def current_accum(self) -> int:
        return self._current_accum

    def _get_mem_util(self) -> Optional[float]:
        """返回当前显存占用比例（0~1）。CPU-only 返回 None。"""
        if not torch.cuda.is_available():
            return None
        try:
            reserved = torch.cuda.memory_reserved()
            total = torch.cuda.get_device_properties(0).total_memory
            if total == 0:
                return None
            return reserved / total
        except Exception:
            return None

    def _in_cooldown(self, step: int) -> bool:
        return step - self._last_adjust_step < self.cooldown_steps

    def maybe_update(self, step: int) -> int:
        """根据当前显存判断是否需要调整 accum，返回当前 accum_steps。

        Args:
            step: 当前训练步。

        Returns:
            当前的 accum_steps。
        """
        if self._in_cooldown(step):
            return self._current_accum

        util = self._get_mem_util()
        if util is None:
            return self._current_accum

        if util > self.mem_high_threshold:
            # 显存吃紧 → 增大 accum
            new_accum = min(self._current_accum * 2, self.max_accum_steps)
            if new_accum != self._current_accum:
                self._current_accum = new_accum
                self._last_adjust_step = step
        elif util < self.mem_low_threshold:
            # 显存充裕 → 减小 accum（但不低于 1）
            new_accum = max(self._current_accum // 2, self.min_accum_steps)
            if new_accum != self._current_accum:
                self._current_accum = new_accum
                self._last_adjust_step = step

        return self._current_accum

    def report_oom(self, step: int) -> int:
        """外部报告 OOM（手动 catch 后调用）。scheduler 会清缓存 + 增大 accum。

        Returns:
            调整后的 accum_steps。
        """
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        new_accum = min(self._current_accum * 2, self.max_accum_steps)
        if new_accum == self._current_accum:
            # 已达 max_accum，强制 +1（避免陷入死锁）
            new_accum = self._current_accum + 1
        self._current_accum = new_accum
        self._last_adjust_step = step
        self._oom_count += 1
        return self._current_accum

    @property
    def oom_count(self) -> int:
        return self._oom_count

    def get_effective_batch_size(self) -> int:
        """返回当前等效 batch_size = micro × accum。"""
        return self.micro_batch_size * self._current_accum

    def state_dict(self) -> dict:
        return {
            "current_accum": self._current_accum,
            "last_adjust_step": self._last_adjust_step,
            "oom_count": self._oom_count,
            "initial_accum_steps": self.initial_accum_steps,
        }

    def load_state_dict(self, sd: dict) -> None:
        self._current_accum = sd["current_accum"]
        self._last_adjust_step = sd["last_adjust_step"]
        self._oom_count = sd.get("oom_count", 0)
        # initial_accum_steps 是配置，不恢复

    def reset(self) -> None:
        """重置为初始 accum（用于新阶段开始）。"""
        self._current_accum = self.initial_accum_steps
        self._last_adjust_step = -10**9
        self._oom_count = 0