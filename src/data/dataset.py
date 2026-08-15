"""Packed sequence Dataset —— Day4 Step 2。

包装 Day3 packing.py 产出的 (N, seq_len) uint16 .npy 为 PyTorch Dataset。

支持 3 种 sidecar（全部可选）：
- src_path (N,) uint8：每行的 source_id（0=fineweb, 1=chinese, ...）
- doc_path (N, seq_len) float32：每 token 所属 doc 的长度（EOS 处归零后重计）

用法：
    ds = PackedDataset(
        bin_path="tokenized/mixed.npy",
        src_path="tokenized/mixed.src.npy",   # 可选
        doc_path="tokenized/mixed.doc.npy",   # 可选
    )
    item = ds[0]
    # item = {
    #     "input_ids": torch.LongTensor of shape (seq_len,),
    #     "source_id": int,                    # 仅当 src_path 提供
    #     "doc_length": torch.FloatTensor of shape (seq_len,),  # 仅当 doc_path 提供
    # }

设计：
- mmap_mode='r' 零拷贝读 .npy（120 GB 也能直接读）
- sidecar 用 mmap 独立加载，互不影响
- 返回 dict 而非 tensor tuple：方便 Day4 后端按需取用；future-proof 加新字段
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset


class PackedDataset(Dataset):
    """Packed sequence Dataset（基于 .npy memmap + 可选 sidecar）。"""

    def __init__(
        self,
        bin_path: str | Path,
        src_path: str | Path | None = None,
        doc_path: str | Path | None = None,
        dtype: torch.dtype = torch.long,
    ) -> None:
        bin_path = Path(bin_path)
        if not bin_path.exists():
            raise FileNotFoundError(f"bin not found: {bin_path}")

        self.data = np.load(bin_path, mmap_mode="r")
        if self.data.dtype != np.uint16:
            raise ValueError(
                f"bin 应为 uint16 token id，got {self.data.dtype}. "
                f"Day3 packing.py 产出格式必须是 uint16。"
            )

        self.src: Optional[np.ndarray] = None
        if src_path is not None:
            src_path = Path(src_path)
            if not src_path.exists():
                raise FileNotFoundError(f"src sidecar not found: {src_path}")
            self.src = np.load(src_path, mmap_mode="r")
            if self.src.shape[0] != self.data.shape[0]:
                raise ValueError(
                    f"src sidecar 行数 ({self.src.shape[0]}) "
                    f"!= bin 行数 ({self.data.shape[0]})"
                )

        self.doc: Optional[np.ndarray] = None
        if doc_path is not None:
            doc_path = Path(doc_path)
            if not doc_path.exists():
                raise FileNotFoundError(f"doc sidecar not found: {doc_path}")
            self.doc = np.load(doc_path, mmap_mode="r")
            if self.doc.shape != self.data.shape:
                raise ValueError(
                    f"doc sidecar shape {self.doc.shape} "
                    f"!= bin shape {self.data.shape}"
                )

        self.dtype = dtype

    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(self, idx: int) -> dict:
        # 主数据：uint16 → int64 → torch.long
        item: dict = {
            "input_ids": torch.as_tensor(
                np.asarray(self.data[idx]).astype(np.int64),
                dtype=self.dtype,
            ),
        }
        if self.src is not None:
            # source_id 是标量（int），不是 tensor；训练时再 batch stack
            item["source_id"] = int(self.src[idx])
        if self.doc is not None:
            # doc_length 每行一个 (seq_len,) tensor；loss 加权用
            item["doc_length"] = torch.as_tensor(
                np.asarray(self.doc[idx]),
                dtype=torch.float32,
            )
        return item