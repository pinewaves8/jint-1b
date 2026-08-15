"""文本生成（贪心 / top-k / top-p 采样）—— Day11 eval 入口。

## 设计

- `generate()`：prefill + 增量 decode，返回完整 token 序列。
- 推理复用模型的 `use_cache` / `past_key_values` 接口（见 transformer.py §4）。
- 采样后处理：temperature 缩放 → top-k 截断 → top-p (nucleus) 累积概率截断。
- `cache_backend`：
  - `'plain'`：直接张量缓存（GQA 和 MLA 都支持）。
  - `'paged'`：PagedKVCache 分块存储（Kimi K3 PagedAttention 落地，仅 GQA）。
    MLA 的 cache 是 latent c（shape 与 KV pool 不同），paged 后端暂不适用。

## decode 语义（诚实标注）

- GQA：增量 decode 与 full forward 逐位一致（已测）。
- MLA：单一 d_c band 内逐位一致；跨动态压缩阈值后自洽但不等（见 mla.py 文档）。
  生成是自洽的——每步都是该长度下的合法 forward。

## 用法

    gen = GenerationConfig(max_new_tokens=128, temperature=0.8, top_p=0.9)
    out_ids = generate(model, prompt_ids, gen)      # (1, prompt_len + 128)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn.functional as F

from ..model.paged_cache import CacheConfig, PagedKVCache
from ..model.transformer import Transformer1B


@dataclass
class GenerationConfig:
    """生成参数。

    do_sample=False 时走贪心（argmax），temperature/top_k/top_p 忽略。
    """

    max_new_tokens: int = 100
    do_sample: bool = False
    temperature: float = 1.0
    top_k: Optional[int] = None
    top_p: Optional[float] = None
    eos_token_id: Optional[int] = None
    pad_token_id: Optional[int] = None
    cache_backend: str = "plain"  # 'plain' | 'paged'
    block_size: int = 16  # paged 后端的 page 大小

    def __post_init__(self) -> None:
        if self.max_new_tokens <= 0:
            raise ValueError(
                f"max_new_tokens must be positive, got {self.max_new_tokens}"
            )
        if self.temperature <= 0:
            raise ValueError(f"temperature must be positive, got {self.temperature}")
        if self.top_k is not None and self.top_k <= 0:
            raise ValueError(f"top_k must be positive, got {self.top_k}")
        if self.top_p is not None and not 0.0 < self.top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if self.cache_backend not in ("plain", "paged"):
            raise ValueError(
                f"cache_backend must be 'plain' or 'paged', got {self.cache_backend!r}"
            )


class PagedKVCacheStore:
    """把 PagedKVCache 接到 decode 路径的适配器（GQA）。

    一个 store 对应一个 sequence。所有层共享同一份 page table（同一 token 顺序
    写入每层的 K/V），按 token 序号定位 block 与 slot。

    职责：
    - 扩容：token 数超过已分配 page 容量时 alloc 新 block（PagedKVCache 内部
      空闲时还会做 idle recycling）
    - append：把新 token 的 (k, v) 写入对应 slot
    - read：按 page table 拼出 (B=1, H_kv, total_len, D_h) 张量，喂给模型
    - 结束释放：free 所有 page（owner 清理；PagedKVCache 是泄漏安全网）
    """

    def __init__(self, model: Transformer1B, block_size: int = 16) -> None:
        if model.config.attn_type != "gqa":
            raise ValueError(
                f"paged cache_backend 仅支持 GQA（MLA cache 是 latent c，"
                f"与 KV pool 形状不同），got attn_type={model.config.attn_type!r}"
            )
        cfg = CacheConfig(
            num_layers=model.config.num_layers,
            num_kv_heads=model.config.num_kv_heads,
            head_dim=model.config.head_dim,
            block_size=block_size,
            total_blocks=1024,
            dtype=torch.float32,  # 生成在 fp32 下做，与模型推理精度一致
        )
        self.model = model
        self.paged = PagedKVCache(cfg)
        self.block_size = block_size
        self.page_table: list[int] = []  # 所有层共享
        self.total_tokens = 0

    def _ensure_capacity(self, needed: int) -> None:
        n_blocks = math.ceil(needed / self.block_size)
        while len(self.page_table) < n_blocks:
            self.page_table.extend(self.paged.alloc(1))

    def write_layer_kv(
        self,
        layer_idx: int,
        k: torch.Tensor,  # (B=1, H_kv, n, D_h) 或 (n, H_kv, D_h)
        v: torch.Tensor,
        start_pos: int,
    ) -> None:
        """写 k/v 到指定层、指定起始位置。

        start_pos 是序列内 token 位置（所有层同一位置）。不改 total_tokens
        （由 commit_tokens 统一推进）——prefill 批量写各层时位置相同。
        """
        if k.dim() == 4:
            if k.shape[0] != 1:
                raise ValueError(f"write_layer_kv 需要 batch=1，got {k.shape[0]}")
            k = k[0].transpose(0, 1)  # (H_kv, n, D_h) → (n, H_kv, D_h)
            v = v[0].transpose(0, 1)
        n_new = k.shape[0]
        self._ensure_capacity(start_pos + n_new)
        for i in range(n_new):
            pos = start_pos + i
            block_id = self.page_table[pos // self.block_size]
            slot = pos % self.block_size
            self.paged.append(
                layer_idx, block_id, k[i : i + 1], v[i : i + 1], offset=slot
            )

    def commit_tokens(self, n_new: int) -> None:
        """推进序列长度（写入新 token 数）。"""
        self._ensure_capacity(self.total_tokens + n_new)
        self.total_tokens += n_new

    def read(self) -> tuple:
        """拼出 past_key_values（每层 (k, v)，(1, H_kv, total, D_h)），喂给模型。"""
        out = []
        for layer_idx in range(self.model.config.num_layers):
            k_flat, v_flat = self.paged.get_kv(layer_idx, self.page_table)
            # (n_blocks*block_size, H_kv, D_h) → (1, H_kv, total, D_h)
            # 注意转置顺序：token 维挪到 dim2，batch 保持 dim0
            k = k_flat[: self.total_tokens].transpose(0, 1).unsqueeze(0)
            v = v_flat[: self.total_tokens].transpose(0, 1).unsqueeze(0)
            out.append((k, v))
        return tuple(out)

    def close(self) -> None:
        """释放所有 page（幂等）。"""
        self.paged.free(list(self.page_table))
        self.page_table = []
        self.total_tokens = 0


def _top_p_filter(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    """Nucleus 截断：保留累积概率达 top_p 的最小集合，其余概率置 0 并重归一。"""
    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
    cumsum = torch.cumsum(sorted_probs, dim=-1)
    # 第一个超过 top_p 的位置之后全部置 0（保底至少保留 1 个）
    remove_mask = cumsum - sorted_probs > top_p
    sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)

    out = torch.zeros_like(probs)
    out.scatter_(-1, sorted_idx, sorted_probs)
    # 可能全部为 0（top_p < 最大概率时保底第一个），重归一
    if out.sum() == 0:
        out[..., 0] = 1.0
        return out
    return out / out.sum(dim=-1, keepdim=True)


def _sample_token(
    logits: torch.Tensor,  # (V,)
    gen: GenerationConfig,
    rng: Optional[torch.Generator],
) -> int:
    """单 token 采样：贪心或 temperature+top_k+top_p。"""
    if not gen.do_sample:
        return int(logits.argmax(dim=-1).item())

    logits = logits / gen.temperature
    if gen.top_k is not None:
        k = min(gen.top_k, logits.numel())
        v, idx = torch.topk(logits, k)
        # 低于第 k 大的都置 -inf
        logits = logits.masked_fill(
            logits < v[..., -1:], float("-inf")
        )
    probs = F.softmax(logits, dim=-1)
    if gen.top_p is not None:
        probs = _top_p_filter(probs, gen.top_p)
    return int(torch.multinomial(probs, num_samples=1, generator=rng).item())


@torch.no_grad()
def generate(
    model: Transformer1B,
    input_ids: torch.Tensor,  # (1, prompt_len)
    gen: GenerationConfig = GenerationConfig(),
    seed: Optional[int] = None,
) -> torch.Tensor:
    """生成完整序列。

    Args:
        model: 训练好的 Transformer1B（eval 模式）。
        input_ids: (1, L) prompt。
        gen: 生成参数。
        seed: 采样随机种子（贪心下忽略）。

    Returns:
        (1, L + n_generated) token ids（遇 EOS 提前停）。

    Raises:
        ValueError: input_ids batch != 1，或 paged 后端 + MLA。
    """
    if input_ids.dim() != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"generate 需要 (1, L) 输入，got {input_ids.shape}")
    model.eval()

    rng = None
    if gen.do_sample:
        rng = torch.Generator(device=input_ids.device)
        if seed is not None:
            rng.manual_seed(seed)

    use_paged = gen.cache_backend == "paged"
    store: Optional[PagedKVCacheStore] = None
    past_key_values = None

    # ===== prefill（prompt 全部 forward，拿 cache）=====
    if use_paged:
        # 先 plain 走一遍拿每层 KV，再搬进 page
        logits, past = model(input_ids, use_cache=True)
        store = PagedKVCacheStore(model, block_size=gen.block_size)
        for layer_idx, kv in enumerate(past):
            store.write_layer_kv(layer_idx, kv[0], kv[1], start_pos=0)
        store.commit_tokens(input_ids.shape[1])
    else:
        logits, past_key_values = model(input_ids, use_cache=True)

    prompt_len = input_ids.shape[1]
    gen_ids = torch.empty(
        (1, prompt_len + gen.max_new_tokens), dtype=input_ids.dtype
    )
    gen_ids[:, :prompt_len] = input_ids

    # ===== 第一个生成 token = prefill 最后位置 logits =====
    # 不能再把 prompt 的 last_token 喂回去（会重复位置 L-1 一次，污染序列）
    first_id = _sample_token(logits[0, -1], gen, rng)
    gen_ids[:, prompt_len] = first_id
    n_generated = 1
    if gen.eos_token_id is not None and first_id == gen.eos_token_id:
        if use_paged and store is not None:
            store.close()
        return gen_ids[:, : prompt_len + n_generated]
    last_token = torch.tensor([[first_id]], dtype=input_ids.dtype)

    # ===== 增量 decode（step 从 1 起，0 已在 prefill 结束）=====
    for step in range(1, gen.max_new_tokens):
        if use_paged:
            # 从 page 读出当前全部 KV，喂给模型
            past_read = store.read()
            logits, past = model(
                last_token, past_key_values=past_read, use_cache=True
            )
            # 取新 token 的 KV（updated cache 的末尾），写回 page
            for layer_idx, kv in enumerate(past):
                n_old = kv[0].shape[2] - 1
                new_k = kv[0][:, :, n_old:, :]
                new_v = kv[1][:, :, n_old:, :]
                store.write_layer_kv(
                    layer_idx, new_k, new_v, start_pos=store.total_tokens
                )
            store.commit_tokens(1)
            store.paged.advance_step()
        else:
            logits, past_key_values = model(
                last_token, past_key_values=past_key_values, use_cache=True
            )

        next_id = _sample_token(logits[0, -1], gen, rng)
        gen_ids[:, prompt_len + n_generated] = next_id
        n_generated += 1
        last_token = torch.tensor([[next_id]], dtype=input_ids.dtype)

        if gen.eos_token_id is not None and next_id == gen.eos_token_id:
            break

    if use_paged and store is not None:
        store.close()

    return gen_ids[:, : prompt_len + n_generated]
