"""选择性梯度检查点 —— Day9 Step 3 自研改良（Kimi K3 稠密核心）。

CLAUDE.md：「动态激活重计算（选择性梯度检查点）」

## Why

### 标准 gradient checkpoint（torch.utils.checkpoint）
把所有 activation 全部 drop，forward 时重算。**显存省 80% 但速度 -30%**。

### 选择性 checkpoint（自研）
只 checkpoint 部分层 / 部分模块，**显存和速度 trade-off 调优**：

- **保留层**：靠近输入的浅层（前 N 层）—— 浅层 activation 重算成本低（attention 的 seq² 项还没爆）
- **checkpoint 层**：靠近输出的深层（后 M 层）—— 深层 activation 大（FFN 8704 dim、26 层）
- **per-block 选择**：每个 TransformerBlock 单独决定是否 checkpoint

### 1B 模型预期收益
- 全部 layer 都 checkpoint：峰值显存 -80%，step 时间 +30%
- 选择性（后 13 层 checkpoint）：峰值显存 -50%，step 时间 +15%
- 关键：保持 bf16 forward + fp32 master weights 兼容

## 设计

### SelectiveCheckpointConfig
```python
@dataclass
class SelectiveCheckpointConfig:
    enabled: bool = True
    # True → 所有层 checkpoint；False → 完全不 checkpoint
    every_n: int = 1          # 每 N 层 checkpoint 1 层（n=1 → 所有层）
    # 早期：every_n=2（半层 checkpoint）
    # 后期：every_n=1（全 checkpoint）
```

### 与 torch.utils.checkpoint 集成
```python
from torch.utils.checkpoint import checkpoint

class CheckpointedBlock(nn.Module):
    def __init__(self, block, use_reentrant=False):
        self.block = block

    def forward(self, x, ...):
        if self.training and self.checkpoint_enabled:
            return checkpoint(self.block, x, ..., use_reentrant=use_reentrant)
        return self.block(x, ...)
```

### Why use_reentrant=False
PyTorch 2.x 推荐 False（不依赖 reentrant autograd）。reentrant=True 在
PyTorch 2.1+ 已 deprecated，且与 bf16 autocast 兼容性差。

## 性能 / 稳定性要点

- **训练时激活，eval 时关闭**：checkpoint 只为节省训练显存
- **reentrant=False**：与 bf16 autocast 兼容
- **deterministic**：与 torch.use_deterministic_algorithms 兼容
- **可逐层配置**：通过 every_n + 起始偏移实现细粒度控制

## Reference
- PyTorch torch.utils.checkpoint
- Kimi K2 / K3 论文：分层 activation recomputation
- DeepSpeed activation checkpointing partition
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


@dataclass
class SelectiveCheckpointConfig:
    """选择性梯度检查点配置。

    Attributes:
        enabled: 是否启用 checkpoint。
        every_n: 每 N 层 checkpoint 1 层（n=1 → 所有层；n=2 → 一半层）。
        start_from: 从第几层开始（0-based）。可控制"后半段 checkpoint"。
    """
    enabled: bool = True
    every_n: int = 1
    start_from: int = 0

    def should_checkpoint(self, layer_idx: int) -> bool:
        """判断第 layer_idx 层是否应该 checkpoint。

        Args:
            layer_idx: 0-based 层号。

        Returns:
            True → 该层 forward 时用 checkpoint 包裹。
        """
        if not self.enabled:
            return False
        if self.every_n <= 0:
            return False  # 防御：避免除 0
        if layer_idx < self.start_from:
            return False
        return (layer_idx - self.start_from) % max(1, self.every_n) == 0


class CheckpointedBlock(nn.Module):
    """对单个 nn.Module 做 checkpoint 包裹。

    用法：
        >>> block = TransformerBlock(...)
        >>> wrapped = CheckpointedBlock(block, enabled=True)
        >>> out = wrapped(x, attention_mask=None, positions=None)
    """

    def __init__(
        self,
        block: nn.Module,
        enabled: bool = True,
        use_reentrant: bool = False,
    ) -> None:
        super().__init__()
        self.block = block
        self.enabled = enabled
        self.use_reentrant = use_reentrant

    def forward(self, *args, **kwargs):
        if self.training and self.enabled:
            # checkpoint 要求 forward 函数接受位置参数；用 lambda 转发
            return checkpoint(self.block, *args, use_reentrant=self.use_reentrant, **kwargs)
        return self.block(*args, **kwargs)

    def extra_repr(self) -> str:
        return f"enabled={self.enabled}, use_reentrant={self.use_reentrant}"


def apply_selective_checkpoint(
    blocks: nn.ModuleList,
    config: SelectiveCheckpointConfig,
    use_reentrant: bool = False,
) -> nn.ModuleList:
    """对 ModuleList 中的每个 block 应用选择性 checkpoint。

    Args:
        blocks: nn.ModuleList of TransformerBlock。
        config: SelectiveCheckpointConfig。
        use_reentrant: 是否用 reentrant autograd。

    Returns:
        新的 ModuleList（部分 block 被 CheckpointedBlock 包裹）。
    """
    new_blocks = nn.ModuleList()
    for i, block in enumerate(blocks):
        if config.should_checkpoint(i):
            new_blocks.append(
                CheckpointedBlock(block, enabled=True, use_reentrant=use_reentrant)
            )
        else:
            new_blocks.append(block)
    return new_blocks


def apply_selective_checkpoint_to_blocks(
    blocks: nn.ModuleList,
    config: SelectiveCheckpointConfig,
) -> int:
    """原地对 blocks 里每个 TransformerBlock 设置 checkpoint_enabled 标志。

    与 apply_selective_checkpoint（包裹成 CheckpointedBlock）的区别：
    - 这里**不改变参数注册路径** —— state_dict key 仍是 blocks.N.attn.*，
      与未启用 checkpoint 的 checkpoint 完全兼容（resume 不丢参数）。
    - 需要 block 支持 checkpoint_enabled 属性（TransformerBlock 已加，Day10）。

    Returns:
        被启用的层数。

    Raises:
        ValueError: 需要 checkpoint 的层不支持 checkpoint_enabled。
    """
    count = 0
    for i, block in enumerate(blocks):
        flag = config.should_checkpoint(i)
        if not hasattr(block, "checkpoint_enabled"):
            if flag:
                raise ValueError(
                    f"block {i} lacks checkpoint_enabled (需要 TransformerBlock)；"
                    "无法启用 selective checkpoint"
                )
            continue
        block.checkpoint_enabled = flag
        count += int(flag)
    return count


def estimate_checkpoint_memory_savings(
    num_layers: int,
    config: SelectiveCheckpointConfig,
) -> dict[str, float]:
    """估算选择性 checkpoint 的显存节省（粗略百分比）。

    Returns:
        dict with keys:
            - checkpointed_layers: 多少层被 checkpoint
            - total_layers: 总层数
            - ratio: checkpointed / total
            - est_mem_savings_pct: 显存节省百分比（粗略：ratio × 80%）
            - est_speed_overhead_pct: 速度损失百分比（粗略：ratio × 30%）
    """
    if not config.enabled or config.every_n <= 0:
        ratio = 0.0
    else:
        checkpointed = sum(
            1 for i in range(num_layers) if config.should_checkpoint(i)
        )
        ratio = checkpointed / max(1, num_layers)

    return {
        "checkpointed_layers": int(ratio * num_layers),
        "total_layers": num_layers,
        "ratio": ratio,
        "est_mem_savings_pct": ratio * 80.0,  # 每层节省 ~80% 显存
        "est_speed_overhead_pct": ratio * 30.0,  # 每层 +30% 时间
    }