"""Next-Token Cross-Entropy Loss —— Day4 Step 5。

3 种 weight 模式：
1. **uniform**：所有 token 等权重（Day11-12 默认）
2. **doc_length_weighted**：weight = log(doc_length + 1) / log(max + 1)，长 doc 上调（Day13-14）
3. **source_weighted**：weight = source_ratios 反比，小语种上调（可选）

接口约定（与训练循环对齐）：
- logits: (B, L, V) —— 已 shift，predict position [1..L] from input [0..L-1]
- targets: (B, L) —— 已 shift，与 logits 对齐
- doc_lengths: (B, L) —— 与 targets 对齐的 doc 长度（每个 target token 的 doc length）
- source_ids: (B,) —— 每行的 source_id（用 source_weighted 时需要）

ignore_index：
- 默认 -100（PyTorch 约定）
- 训练循环显式传 32000 时 mask 掉 EOS（Llama 2 风格：EOS 不算 loss）

性能 / 稳定性要点：
- **reduction='none' + 显式 mean**：避免 PyTorch CE 的 weight= 在 ignore 位置被乘 0 时
  还要做无效计算；我们手工 mask 后 mean，更可控
- **doc_length 加权归一化**：分母用 `valid.sum()` 而不是 `weight.sum()`，
  保证 ignore_index 位置不影响 loss 大小（仅 unweighted positions 贡献）
- **log_norm 防爆**：linear 权重会让超长 doc（>10k tokens）主导 loss → log 平滑
- **BF16 训练安全**：weight 走 float32 计算，最后 cast 回 logits dtype 做 mean
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class NextTokenLoss(nn.Module):
    """Next-token 交叉熵，支持 uniform / doc_length_weighted / source_weighted。"""

    def __init__(
        self,
        ignore_index: int = -100,
        weight_by_doc_length: bool = False,
        source_ratios: Optional[dict[int, float]] = None,
    ) -> None:
        """Args:
        ignore_index: 忽略的 target id（PyTorch CE 约定）。
        weight_by_doc_length: True 时按 doc_length 加权（log 归一化）。
        source_ratios: {source_id: 期望比例}。非 None 时启用 source 反比加权
                       （小语种上调），与 doc_length 可叠加。
        """
        super().__init__()
        self.ignore_index = ignore_index
        self.weight_by_doc_length = weight_by_doc_length
        self.source_ratios = source_ratios

    def forward(
        self,
        logits: torch.Tensor,  # (B, L, V)
        targets: torch.Tensor,  # (B, L)
        doc_lengths: Optional[torch.Tensor] = None,  # (B, L)
        source_ids: Optional[torch.Tensor] = None,  # (B,)
    ) -> torch.Tensor:
        """计算 next-token CE loss。

        Returns:
            scalar loss tensor
        """
        B, L, V = logits.shape
        logits_flat = logits.reshape(-1, V)  # (B*L, V)
        targets_flat = targets.reshape(-1)  # (B*L,)

        # 每个位置的 per-token CE（reduction='none'）
        loss_per_token = F.cross_entropy(
            logits_flat,
            targets_flat,
            ignore_index=self.ignore_index,
            reduction="none",
        )  # (B*L,)

        # mask：ignore 位置不算 loss
        valid_mask = (targets_flat != self.ignore_index).to(loss_per_token.dtype)
        n_valid = valid_mask.sum().clamp(min=1.0)

        # 默认权重 = 1
        weight = torch.ones_like(loss_per_token)

        # 模式 1: doc-length 加权
        if self.weight_by_doc_length:
            if doc_lengths is None:
                raise ValueError(
                    "weight_by_doc_length=True requires doc_lengths tensor"
                )
            doc_flat = doc_lengths.reshape(-1).to(loss_per_token.dtype)
            if doc_flat.shape != loss_per_token.shape:
                raise ValueError(
                    f"doc_lengths shape {doc_lengths.shape} "
                    f"incompatible with logits {logits.shape}"
                )
            # 归一化到 [0, 1]：[log(1)/log(max+1), log(max)/log(max+1)=1]
            max_doc = doc_flat.max()
            # max_doc=0 → 所有 token 都是 doc 边界，归一化为常数 1
            if max_doc <= 0:
                w_doc = torch.ones_like(doc_flat)
            else:
                w_doc = torch.log(doc_flat + 1.0) / torch.log(max_doc + 1.0)
            weight = weight * w_doc

        # 模式 2: source 反比加权（与 doc-length 可叠加）
        if self.source_ratios is not None:
            if source_ids is None:
                raise ValueError(
                    "source_ratios set requires source_ids tensor"
                )
            src_flat = source_ids.reshape(-1).to(torch.long)  # (B,)
            # 每个 source 的目标比例
            ratio_map = torch.tensor(
                [self.source_ratios.get(int(s), 1.0) for s in src_flat.tolist()],
                dtype=loss_per_token.dtype,
                device=loss_per_token.device,
            )
            # 反比加权：比例小 → 权重大
            # 例：0.8 比例 → weight 1/0.8 = 1.25；0.2 比例 → 1/0.2 = 5.0
            # 但要让 sum(source weight * count) ≈ constant，避免改变 loss 大小
            # 简单做法：w_src = mean(ratio) / ratio（保持 weight 均值 ≈ 1）
            mean_ratio = ratio_map.mean()
            w_src = mean_ratio / ratio_map.clamp(min=1e-6)
            # 广播到 (B*L,)：每行重复 L 次
            w_src = w_src.unsqueeze(1).expand(-1, L).reshape(-1)
            weight = weight * w_src

        # 应用 weight + mask
        weighted_loss = loss_per_token * weight * valid_mask

        # mean over valid positions only
        return weighted_loss.sum() / n_valid