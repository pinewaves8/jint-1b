"""Batch collate —— Day4 Step 4。

将 PackedDataset 的 list[dict] 样本合并为一个 dict batch tensor。

输入样本（来自 PackedDataset.__getitem__）：
    {
        "input_ids":  torch.LongTensor (seq_len,),
        "source_id":  int               (optional)
        "doc_length": torch.FloatTensor (seq_len,) (optional)
    }

输出 batch：
    {
        "input_ids":  torch.LongTensor (B, seq_len),
        "source_id":  torch.LongTensor (B,)         (optional)
        "doc_length": torch.FloatTensor (B, seq_len) (optional)
    }

性能 / 稳定性要点：
- **保留 sidecar 一致性**：output key 完全镜像 input key；任意 sample 缺该字段则整 batch 缺
  → 训练循环据此判断是否启用 doc-length weighting（一致性比完整性重要）
- **source_id 转为 LongTensor**：loss / log 接口统一接收 tensor；int 列表也行但 tensor 更稳
- **非 contiguous input_ids** （mmap 来） → torch.as_tensor 已经处理，无需 .contiguous()
"""

from __future__ import annotations

from typing import Optional

import torch


def collate_packed_sequences(batch: list[dict]) -> dict:
    """将 list[dict] 样本合并为一个 dict batch tensor。

    Args:
        batch: list of samples from PackedDataset.__getitem__.
               All samples must agree on which sidecar keys are present.
               sequence lengths must match across samples in the batch
               (this is true for packed data — every row is seq_len tokens).

    Returns:
        dict with batched tensors. Keys depend on input samples.

    Raises:
        ValueError: if samples disagree on sidecar presence (mixed opt-in).
        ValueError: if input_ids shape differs across samples.
    """
    if len(batch) == 0:
        raise ValueError("collate_packed_sequences: batch must be non-empty")

    # 确定本 batch 包含哪些 key（用第一个 sample 做参考；后面样本必须一致）
    first = batch[0]
    has_source = "source_id" in first
    has_doc = "doc_length" in first

    # 一致性校验：避免「batch 内有的有 source 有的没有」的混淆
    for i, sample in enumerate(batch):
        if ("source_id" in sample) != has_source:
            raise ValueError(
                f"sample {i} has source_id={('source_id' in sample)}, "
                f"but first sample has source_id={has_source}. "
                f"All samples in a batch must agree on sidecar presence."
            )
        if ("doc_length" in sample) != has_doc:
            raise ValueError(
                f"sample {i} has doc_length={('doc_length' in sample)}, "
                f"but first sample has doc_length={has_doc}. "
                f"All samples in a batch must agree on sidecar presence."
            )

    # 主字段：stack 到 (B, seq_len)
    input_ids = torch.stack([s["input_ids"] for s in batch], dim=0)
    ref_shape = input_ids.shape
    for i, s in enumerate(batch):
        if s["input_ids"].shape != ref_shape[1:]:
            raise ValueError(
                f"sample {i} input_ids shape {s['input_ids'].shape} "
                f"!= expected {ref_shape[1:]}"
            )

    out: dict = {"input_ids": input_ids}

    if has_source:
        out["source_id"] = torch.tensor(
            [s["source_id"] for s in batch], dtype=torch.long
        )

    if has_doc:
        out["doc_length"] = torch.stack([s["doc_length"] for s in batch], dim=0)

    return out