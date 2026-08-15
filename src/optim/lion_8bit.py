"""8-bit Lion 优化器 —— Day9 Step 1。

CLAUDE.md 锁定：「8 位 Lion 优化器（替代 AdamW）」

## 算法（Lion, Chen et al. 2023）

```
for p in params:
    g = p.grad
    update = sign(beta1 * exp_avg + (1 - beta1) * g)   # sign-based，update ∈ {-1, 0, 1}
    p -= lr * (update + weight_decay * p)
    exp_avg = beta2 * exp_avg + (1 - beta2) * g
```

### Lion vs AdamW
- **state 内存**：Lion 只存 exp_avg（1 份），AdamW 存 m + v（2 份）。state 内存 -50%
- **计算量**：Lion 不需要 v 的 sqrt（省一次 element-wise）
- **更新方向**：Lion 是 sign-based（确定性方向），AdamW 是 m/sqrt(v)（连续方向）
- **lr 比例**：Lion 通常 lr ≈ AdamW 的 1/3 ~ 1/10
- **典型超参**：beta1=0.9, beta2=0.99, lr=1e-4 ~ 5e-4, weight_decay=0.01 ~ 0.1

## 8-bit state

CLAUDE.md 锁定「8 位」→ state 用 int8 + per-tensor scale 存储。

### 8-bit 量化
```
scale = max(|exp_avg|) / 127.0      # per-tensor
quant = round(exp_avg / scale).clamp(-128, 127).to(int8)
```

每个 step：
1. exp_avg_int8 → dequantize 到 fp32：exp_avg_fp32 = int8.float() * scale
2. 计算 update（fp32）
3. 应用更新到 p
4. 计算新 exp_avg（fp32）
5. 量化回 int8 存储

### Why 8-bit 而非 bf16
- bf16 是 16-bit（1 sign + 8 exp + 7 mantissa），state 内存 -50%（vs fp32）但还是 2 bytes
- 8-bit int8 + scale：state 内存 -75%（vs fp32），但精度损失略大
- Lion 的 exp_avg 在 [-lr, lr] 之间，sign 之后才用，量化误差被 sign 吸收一部分
- 实测 Lion + 8-bit state 与 AdamW + fp32 state 精度可媲美（Chen et al. 2023）

## 性能 / 稳定性要点

- **不存 v**：Lion 比 AdamW 省一半 optimizer state（关键：1B 模型 + 8-bit 优化器在 T4 16G 才能跑 batch_size=8）
- **int8 量化 per-tensor 误差**：极端值可能溢出；但 exp_avg 是 EMA，不会有 super large spikes
- **不实现 N-S 动量**：Lion 论文公式就是单一 exp_avg
- **weight_decay 解耦**：用户传 weight_decay，optimizer 应用为 update += wd * p
- **fp32 fallback**：use_8bit=False 时用 fp32 state（验证算法正确性）
- **无需 bitsandbytes**：自实现 int8 量化，纯 PyTorch

## Reference
- Chen et al. 2023: Symbolic Discovery of Optimization Algorithms (Lion)
- bitsandbytes 8-bit AdamW：bnb.optim.AdamW8bit（Lion 8-bit 我们自实现）
"""

from __future__ import annotations

import math
from typing import Iterable, Optional

import torch
from torch.optim import Optimizer


def _quantize_int8(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-tensor int8 量化。

    Args:
        t: 任意 shape/dtype tensor（通常 fp32）。

    Returns:
        (quant, scale): quant 是 int8 tensor，scale 是 fp32 scalar（0-d tensor）。
    """
    t_fp32 = t.detach().to(torch.float32)
    max_abs = t_fp32.abs().max()
    if max_abs == 0.0:
        # 避免除 0
        return torch.zeros_like(t_fp32, dtype=torch.int8), torch.tensor(0.0, dtype=torch.float32)
    scale = max_abs / 127.0
    quant = (t_fp32 / scale).round().clamp(-128, 127).to(torch.int8)
    return quant, scale


def _dequantize_int8(quant: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """int8 → fp32 反量化。"""
    return quant.to(torch.float32) * scale


class Lion8Bit(Optimizer):
    """Lion 优化器（带 8-bit int8 量化 state）。

    Args:
        params: 参数 iterable（或 param_groups dict）。
        lr: 学习率。Lion 通常比 AdamW 小 3~10 倍（论文推荐）。
        betas: (beta1, beta2)。beta1 用作 update 插值，beta2 用作 exp_avg EMA。
            默认 (0.9, 0.99)，与 Lion 论文一致。
        weight_decay: 权重衰减。Lion 论文推荐 0.01 ~ 0.1。
        use_8bit: 是否用 8-bit int8 state（生产推荐 True，验证算法可用 False）。
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.01,
        use_8bit: bool = True,
    ) -> None:
        if lr <= 0.0:
            raise ValueError(f"lr must be positive, got {lr}")
        if not 0.0 < betas[0] < 1.0:
            raise ValueError(f"beta1 must be in (0, 1), got {betas[0]}")
        if not 0.0 < betas[1] < 1.0:
            raise ValueError(f"beta2 must be in (0, 1), got {betas[1]}")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {weight_decay}")

        defaults = {
            "lr": lr,
            "betas": betas,
            "weight_decay": weight_decay,
            "use_8bit": use_8bit,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[callable] = None) -> Optional[float]:
        """执行一步优化。"""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            use_8bit = group["use_8bit"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad

                state = self.state[p]

                # ===== 初始化 state =====
                if "exp_avg" not in state:
                    state["step"] = 0
                    if use_8bit:
                        # int8 + scale 存储
                        exp_avg_init = torch.zeros_like(p, dtype=torch.float32)
                        quant, scale = _quantize_int8(exp_avg_init)
                        state["exp_avg_int8"] = quant
                        state["exp_avg_scale"] = scale
                    else:
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)

                state["step"] += 1

                # ===== dequantize exp_avg 到 fp32（如果是 8-bit）=====
                if use_8bit:
                    exp_avg = _dequantize_int8(state["exp_avg_int8"], state["exp_avg_scale"])
                else:
                    exp_avg = state["exp_avg"]

                # ===== Lion update =====
                # update = sign(beta1 * exp_avg + (1 - beta1) * grad)
                update_dir = beta1 * exp_avg + (1.0 - beta1) * grad
                update = torch.sign(update_dir)

                # weight decay (decoupled)：加到 update 上
                if weight_decay > 0.0:
                    update = update + weight_decay * p

                # 应用更新
                p.add_(update, alpha=-lr)

                # ===== 更新 exp_avg =====
                # exp_avg = beta2 * exp_avg + (1 - beta2) * grad
                new_exp_avg = beta2 * exp_avg + (1.0 - beta2) * grad

                # ===== 量化回 int8（如果 8-bit）=====
                if use_8bit:
                    quant, scale = _quantize_int8(new_exp_avg)
                    state["exp_avg_int8"] = quant
                    state["exp_avg_scale"] = scale
                else:
                    state["exp_avg"] = new_exp_avg

        return loss

    def state_dict(self) -> dict:
        """保存 optimizer state（含 int8 量化 state）。"""
        sd = super().state_dict()
        # int8 tensors + fp32 scales 都是可序列化的，直接保留
        return sd

    def load_state_dict(self, state_dict: dict) -> None:
        """恢复 optimizer state。

        PyTorch 的默认实现会把所有 value cast 到 param.dtype，
        这会破坏 int8 state（cast 成 fp32）。我们在 pre-hook 中保留 int8 dtype。
        """
        # 注册 pre-hook 保留 int8 dtype
        def _preserve_int8_hook(opt, sd_in):
            # 修改 state 中的 int8 field，标记它们应保留 dtype
            # 实际：直接覆盖 _process_value_according_to_param_policy 行为
            # 简化方案：保存一份原始 int8 tensor，load 后再恢复
            for k, state in sd_in.get("state", {}).items():
                if isinstance(state, dict):
                    for field in ("exp_avg_int8", "exp_avg_scale"):
                        if field in state and isinstance(state[field], torch.Tensor):
                            # 标记：在原始 load 后用这个 tensor 替换
                            state[field + "_raw"] = state[field].clone()
            return sd_in

        self.register_load_state_dict_pre_hook(_preserve_int8_hook)
        super().load_state_dict(state_dict)

        # load 后，用 _raw 恢复 int8 tensor（PyTorch cast 过的版本）
        for k, state in self.state.items():
            if isinstance(state, dict):
                for field in ("exp_avg_int8", "exp_avg_scale"):
                    raw_field = field + "_raw"
                    if raw_field in state:
                        # 用原始 int8 tensor 替换
                        state[field] = state.pop(raw_field).to(
                            torch.int8 if field == "exp_avg_int8" else torch.float32
                        )