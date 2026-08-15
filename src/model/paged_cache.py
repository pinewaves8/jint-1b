"""Paged KV Cache with Idle Block Recycling —— Day7 Step 2。

## 设计

### PagedAttention 基础（Kimi K3 / vLLM 风格）
KV cache 不再按 (batch, head, seq_len) 整体分配，而是按 page (block) 分配：
- 每 page = block_size 个 token 的 K/V
- 每 sequence 持有一个 page table：[page_id_0, page_id_1, ...] 映射 position → physical block
- 优势：
  - 内存按需分配（prefill 时增量 alloc，decode 时按需 alloc）
  - 共享 page（beam search、parallel sampling 同一前缀可共享 KV）
  - 碎片化少

### Idle Block Recycling（CLAUDE.md 自研）
当 sequence 完成推理后，其 page 应释放回 free pool。
但如果 sequence 仍在 KV cache 中"闲置"（最近没访问），也可以回收给其他 sequence：
- 维护 last_used_step（每次访问时更新）
- 定期扫描，超过 max_idle_steps 的 page 被强制回收
- 引用计数保护正在使用的 page

### 简化（Day7 范围）
- 不实现 reference counting 共享（vLLM 完整版支持 beam search 共享）
- 实现 alloc / free / append / read + idle recycling
- 不涉及 CUDA Tensor，直接用 torch.Tensor（CPU 即可）

## 性能 / 稳定性要点
- **预分配 pool**：避免运行时分配小 tensor（碎片化、GC 抖动）
- **block_size 默认 16**：太小 → page table 大；太大 → 浪费
- **append 边界检查**：写满 block 必须先 alloc 新 block，否则报错
- **free 幂等**：同一 block_id free 多次不报错（防御性）

## Reference
- vLLM PagedAttention: https://blog.vllm.ai/2023/06/20/vllm.html
- Kimi K3 (Moonshot) 长上下文 KV cache 设计
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch


@dataclass
class CacheConfig:
    """PagedKVCache 配置。"""

    num_layers: int
    num_kv_heads: int
    head_dim: int
    block_size: int = 16
    total_blocks: int = 1024
    dtype: torch.dtype = torch.float16
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.block_size <= 0:
            raise ValueError(f"block_size must be positive, got {self.block_size}")
        if self.total_blocks <= 0:
            raise ValueError(
                f"total_blocks must be positive, got {self.total_blocks}"
            )
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {self.num_layers}")
        if self.num_kv_heads <= 0:
            raise ValueError(f"num_kv_heads must be positive, got {self.num_kv_heads}")
        if self.head_dim <= 0:
            raise ValueError(f"head_dim must be positive, got {self.head_dim}")


class PagedKVCache:
    """Paged KV Cache with idle block recycling.

    Storage layout:
        k_pool[layer][block_id] shape: (block_size, num_kv_heads, head_dim)
        v_pool[layer][block_id] shape: (block_size, num_kv_heads, head_dim)

    实际用一个连续 tensor（num_layers, total_blocks, block_size, num_kv_heads, head_dim）
    便于 GPU 一次分配。
    """

    def __init__(self, config: CacheConfig) -> None:
        # CacheConfig.__post_init__ already validates basic invariants.
        self.config = config

        # 预分配 pool：(num_layers, total_blocks, block_size, num_kv_heads, head_dim)
        k_shape = (
            config.num_layers,
            config.total_blocks,
            config.block_size,
            config.num_kv_heads,
            config.head_dim,
        )
        v_shape = k_shape
        self.k_pool = torch.zeros(k_shape, dtype=config.dtype, device=config.device)
        self.v_pool = torch.zeros(v_shape, dtype=config.dtype, device=config.device)

        # Free list (stack of free block_ids)
        self.free_blocks: list[int] = list(range(config.total_blocks))
        # O(1) 成员检查镜像：free()/recycle 的幂等判断不再 O(n) 扫 list。
        # 注意保持与 free_blocks 同步（alloc / free / recycle 三处都要更新）。
        self._free_set: set[int] = set(self.free_blocks)

        # Per-block tracking
        self.ref_count: list[int] = [0] * config.total_blocks
        self.last_used_step: list[int] = [0] * config.total_blocks
        self.block_owner: list[Optional[int]] = [None] * config.total_blocks
        # block_owner[i] = sequence_id that owns block i（None = free）

        # Global step counter
        self.step_counter: int = 0
        # Allocations log（debug 用）
        self._alloc_count: int = 0
        self._free_count: int = 0

    # ====== 容量查询 ======

    def num_free_blocks(self) -> int:
        return len(self.free_blocks)

    def num_used_blocks(self) -> int:
        return self.config.total_blocks - len(self.free_blocks)

    # ====== alloc / free ======

    def alloc(self, n_blocks: int = 1) -> list[int]:
        """分配 n_blocks 个新 block。

        Returns:
            list of block_ids（长度 n_blocks）。
            若 pool 耗尽会先尝试 idle recycling。

        Raises:
            RuntimeError: pool 真的耗尽（recycling 后仍不足）。
        """
        if n_blocks <= 0:
            raise ValueError(f"n_blocks must be positive, got {n_blocks}")

        if len(self.free_blocks) < n_blocks:
            # 尝试 idle recycling
            self._try_recycle_idle(min_needed=n_blocks)
            if len(self.free_blocks) < n_blocks:
                raise RuntimeError(
                    f"PagedKVCache: cannot allocate {n_blocks} blocks, "
                    f"only {len(self.free_blocks)} free even after recycling. "
                    f"Total: {self.config.total_blocks}"
                )

        block_ids = self.free_blocks[:n_blocks]
        self.free_blocks = self.free_blocks[n_blocks:]
        self._free_set.difference_update(block_ids)

        for bid in block_ids:
            self.ref_count[bid] = 1
            self.last_used_step[bid] = self.step_counter
            # owner 不在这里设置（alloc 不绑定 owner，由调用方写）

        self._alloc_count += n_blocks
        return block_ids

    def free(self, block_ids: list[int]) -> None:
        """释放 block_ids 回 free pool（幂等）。

        重复 free 同一个 block_id 不报错（防御性）。
        """
        for bid in block_ids:
            if not 0 <= bid < self.config.total_blocks:
                raise ValueError(
                    f"block_id {bid} out of range [0, {self.config.total_blocks})"
                )
            if bid in self._free_set:
                # 已经在 free 列表里 → 幂等忽略
                continue
            self.free_blocks.append(bid)
            self._free_set.add(bid)
            self.ref_count[bid] = 0
            self.last_used_step[bid] = 0
            self.block_owner[bid] = None
            self._free_count += 1

    def _touch(self, block_ids: list[int]) -> None:
        """更新 block 的 last_used_step 为当前 step。"""
        for bid in block_ids:
            if 0 <= bid < self.config.total_blocks:
                self.last_used_step[bid] = self.step_counter

    # ====== append / read ======

    def append(
        self,
        layer_idx: int,
        block_id: int,
        k: torch.Tensor,  # (n_new, num_kv_heads, head_dim) or (block_size, ...)
        v: torch.Tensor,
        offset: int = 0,
    ) -> None:
        """写入 K/V 到指定 block。

        Args:
            layer_idx: layer 索引。
            block_id: 目标 block。
            k, v: 写入张量。shape 必须匹配 block 的 (n, num_kv_heads, head_dim) 其中 n <= block_size。
            offset: 写入起始 slot（block 内 token 偏移）。incremental decode 里
                一个 block 分多次 append（每次 1 token）时用。默认 0 保持向后兼容。
        """
        if not 0 <= layer_idx < self.config.num_layers:
            raise ValueError(
                f"layer_idx {layer_idx} out of range [0, {self.config.num_layers})"
            )
        if not 0 <= block_id < self.config.total_blocks:
            raise ValueError(
                f"block_id {block_id} out of range [0, {self.config.total_blocks})"
            )

        n_new = k.shape[0]
        if offset < 0 or offset + n_new > self.config.block_size:
            raise ValueError(
                f"offset {offset} + n_new {n_new} exceeds block_size "
                f"{self.config.block_size}"
            )
        if k.shape != (n_new, self.config.num_kv_heads, self.config.head_dim):
            raise ValueError(
                f"k shape {k.shape} != expected "
                f"({n_new}, {self.config.num_kv_heads}, {self.config.head_dim})"
            )
        if v.shape != k.shape:
            raise ValueError(f"v shape {v.shape} != k shape {k.shape}")

        # 写入 pool（offset 起 n_new 行；默认 offset=0 即覆盖式写 block 前部）
        self.k_pool[layer_idx, block_id, offset : offset + n_new] = k.to(self.config.dtype)
        self.v_pool[layer_idx, block_id, offset : offset + n_new] = v.to(self.config.dtype)
        self._touch([block_id])

    def get_kv(
        self,
        layer_idx: int,
        block_ids: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """从多个 block 读取 K/V，按 block_id 顺序拼接。

        Returns:
            (k, v) shape: (n_blocks * block_size, num_kv_heads, head_dim)
                注意：调用方需自己处理有效 token 数（部分 block 可能不满）
        """
        if not 0 <= layer_idx < self.config.num_layers:
            raise ValueError(
                f"layer_idx {layer_idx} out of range [0, {self.config.num_layers})"
            )
        if not block_ids:
            raise ValueError("block_ids must be non-empty")

        # gather 多个 block
        block_ids_tensor = torch.tensor(block_ids, dtype=torch.long, device=self.k_pool.device)
        k_gathered = self.k_pool[layer_idx, block_ids_tensor]  # (n_blocks, block_size, num_kv_heads, head_dim)
        v_gathered = self.v_pool[layer_idx, block_ids_tensor]

        # reshape 成 (n_blocks * block_size, num_kv_heads, head_dim)
        k_flat = k_gathered.reshape(-1, self.config.num_kv_heads, self.config.head_dim)
        v_flat = v_gathered.reshape(-1, self.config.num_kv_heads, self.config.head_dim)

        self._touch(block_ids)
        return k_flat, v_flat

    # ====== idle recycling ======

    def _try_recycle_idle(self, min_needed: int) -> int:
        """回收闲置 block（last_used 超过 max_idle_steps）。

        Returns:
            回收的 block 数。
        """
        # 默认 max_idle_steps：总 step 数的 10% 或 100 step（取大）
        max_idle = max(100, self.step_counter // 10)
        threshold = self.step_counter - max_idle
        recycled = 0

        # 找出 ref_count == 0 且 last_used < threshold 的 block
        # 实际：ref_count == 0 的 block 应该已经在 free_blocks 里
        # 这里处理"序列已结束但 block_owner 还在"的情况——简化：ref_count > 0 但 owner 已结束
        # Day7 简化：直接基于 ref_count == 0 && last_used < threshold
        # （owner 由调用方维护，cache 本身只管 ref_count）

        # 当前 free_blocks 里的 block ref_count == 0，last_used 也已经重置为 0
        # 所以 free_blocks 都是可用的；这里"recycle"其实没额外可做
        # 真正能回收的是 ref_count == 0 但还在 used 状态的（owner 已 finished 但没显式 free）
        # → 调用方应在 owner 结束时显式 free
        # 为 API 完整性，留一个 stub：扫描 ref_count == 0 的并补充到 free_blocks

        # 找出 ref_count == 0 但不在 free_blocks 的 block
        # （这种 block 一定是 owner 漏 free 的）
        for bid in range(self.config.total_blocks):
            if self.ref_count[bid] == 0 and bid not in self._free_set:
                # 额外检查：last_used 早于阈值（防御性）
                if self.last_used_step[bid] < threshold:
                    self.free_blocks.append(bid)
                    self._free_set.add(bid)
                    self.block_owner[bid] = None
                    recycled += 1
                    if recycled >= min_needed:
                        break

        return recycled

    def advance_step(self) -> None:
        """每一步推理调用一次（推进 step counter）。"""
        self.step_counter += 1

    # ====== debug ======

    def stats(self) -> dict:
        return {
            "total_blocks": self.config.total_blocks,
            "free_blocks": len(self.free_blocks),
            "used_blocks": self.num_used_blocks(),
            "step": self.step_counter,
            "alloc_calls": self._alloc_count,
            "free_calls": self._free_count,
        }