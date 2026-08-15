"""Transformer1B —— Day8 完整 1B 模型装配。

CLAUDE.md 锁定架构（configs/base_1b.json）：
- hidden_dim = 2048
- num_layers = 26
- GQA：32 query heads / 8 kv heads
- FFN：8704（SwiGLU, no bias）
- 原生 ctx 8192，RoPE 外推 32k
- tie_word_embeddings = false（lm_head 与 embed_tokens 各自独立）

## 全部已实现模块的整合

| 模块 | Day | 在本文件中如何用 |
|---|---|---|
| RMSNorm | 5 | attn_norm / ffn_norm / final_norm |
| RotaryEmbedding | 5 | 每层 attn 内部 |
| SwiGLU | 5 | 每 block FFN |
| GroupedQueryAttention | 5 | GQA 层（attn_type='gqa'） |
| MultiheadLatentAttention | 6 | MLA 层（attn_type='mla'） |
| LayeredHybridSWA | 7 | 按 layer_idx 查 window size |
| PagedKVCache | 7 | textgen generate 的存储后端（分块分配 + 闲置回收） |
| TransformerBlock | 7 | 26 个 |

## 设计

### 1. 配置驱动
`Base1BConfig` dataclass 解析 configs/base_1b.json，
所有字段都有默认值（与 CLAUDE.md 一致）。
无需配置也能直接构造默认 1B 模型。

### 2. 每层 attention 类型
- `attn_type='gqa'`：所有层用 GroupedQueryAttention
- `attn_type='mla'`：所有层用 MultiheadLatentAttention
- `attn_type='mixed'`：底层 MLA + 顶层 GQA（DeepSeek V3 风格，**目前未实现**）

### 3. 分层 SWA
- 默认：`swa_layer_buckets=[(0, 20, 4096), (20, 26, None)]`
- 底层 20 层 SWA w=4096，顶层 6 层 global
- 注：CLAUDE.md 只说"底层局部窗口 4096，顶层全局"，没明确比例
  → 20/6 是合理分配（**speculative decision，已 flag**）

### 4. KV cache 推理接口（Day11 接线）
- `forward(input_ids, past_key_values=None, use_cache=False)`
- `past_key_values=None` 且 `use_cache=False` → 训练 / prefill 全 forward，只返回 logits
- `use_cache=True` → 返回 `(logits, new_cache)`；`past_key_values=None` 时为
  prefill-with-cache，一次性返回全量 KV
- `past_key_values` 是逐层缓存的 tuple，每层：
  - GQA：`(k, v)`，k/v shape `(B, H_kv, past_len, D_h)`（rope 后、未广播）
  - MLA：latent `c`，shape `(B, past_len, latent_dim)`（见 mla.py 的代价标注）
- decode 时 `positions` 自动接续 `past_len..past_len+L-1`（RoPE 按绝对位置）
- PagedKVCache 是 textgen.generate 的存储后端（分块 + 闲置回收），不在本接口内

## 性能 / 稳定性要点

- **fp32 RMSNorm**：与 Day5 一致（attn_norm / ffn_norm / final_norm）
- **默认 tie_word_embeddings=False**：与 base_1b.json 一致
- **不实现自适应 dropout / 选择性 checkpoint**：这些是训练循环的事（Day9）
- **不实现 8-bit Lion**：训练循环管

## 1B 配置参数统计（估算）

```
embed_tokens:    2048 * 32006 = 65.5M
26 blocks:       26 * (~64M)  = 1.66B
final_norm:      2048         = 0.002M
lm_head:         2048 * 32006 = 65.5M
--------------------------------
Total:                          ≈ 1.79B params（与"1B"接近，CLAUDE.md 未严格 1.0B）
```

## Reference
- LLaMA 2 7B: 7B params, hidden 4096, 32 layers
- DeepSeek V3 16B (dense part): 隐藏维度等比例缩放
- Kimi K2: 1T MoE，稠密部分架构与本模型同思路
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import torch
import torch.nn as nn

from .attention import GroupedQueryAttention
from .block import TransformerBlock
from .mla import MultiheadLatentAttention
from .rmsnorm import RMSNorm
from .rope import RotaryEmbedding
from .swa import LayeredHybridSWA


@dataclass
class Base1BConfig:
    """1B 稠密 Transformer 配置（与 configs/base_1b.json 一致）。"""

    # ===== 架构硬参数（CLAUDE.md 锁定，未授权不得修改）=====
    hidden_dim: int = 2048
    num_layers: int = 26
    num_query_heads: int = 32
    num_kv_heads: int = 8
    head_dim: int = 64  # = hidden_dim / num_query_heads
    ffn_dim: int = 8704

    # ===== 词表 =====
    vocab_size: int = 32006  # 32000 BPE + 6 special tokens

    # ===== 上下文 =====
    native_context: int = 8192
    rope_extrapolation_max: int = 32768  # 32k RoPE 外推
    rope_theta: float = 10000.0

    # ===== 归一化 =====
    rms_norm_eps: float = 1e-6

    # ===== Embedding / Head =====
    tie_word_embeddings: bool = False  # base_1b.json 锁定 false

    # ===== 注意力类型 =====
    # 'gqa': 所有层用 GroupedQueryAttention（默认）
    # 'mla': 所有层用 MultiheadLatentAttention
    attn_type: str = "gqa"

    # MLA 参数（attn_type='mla' 时用）
    mla_latent_dim: int = 256
    mla_dynamic_compression: Optional[list[tuple[int, int]]] = None  # 默认 None → 用 base config

    # ===== 分层 SWA =====
    # list of (start_layer, end_layer, window_size)；window_size=None = global
    # 默认：底层 0-19 SWA w=4096，顶层 20-25 global（speculative decision）
    swa_layer_buckets: list[tuple[int, int, Optional[int]]] = field(
        default_factory=lambda: [(0, 20, 4096), (20, 26, None)]
    )

    # ===== Bias =====
    bias: bool = False  # 所有 Linear 无 bias（CLAUDE.md 锁定）

    # ===== Dropout =====
    dropout: float = 0.0  # 预训练默认 0.0

    def __post_init__(self) -> None:
        """配置校验。"""
        if self.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {self.hidden_dim}")
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {self.num_layers}")
        if self.num_query_heads <= 0:
            raise ValueError(
                f"num_query_heads must be positive, got {self.num_query_heads}"
            )
        if self.num_kv_heads <= 0:
            raise ValueError(f"num_kv_heads must be positive, got {self.num_kv_heads}")
        # MLA 不需要 num_query_heads % num_kv_heads == 0（无 GQA 概念）
        if self.attn_type == "gqa":
            if self.num_query_heads % self.num_kv_heads != 0:
                raise ValueError(
                    f"num_query_heads {self.num_query_heads} must be divisible by "
                    f"num_kv_heads {self.num_kv_heads} (GQA requires even grouping)"
                )
        if self.head_dim * self.num_query_heads != self.hidden_dim:
            raise ValueError(
                f"head_dim * num_query_heads ({self.head_dim * self.num_query_heads}) "
                f"!= hidden_dim ({self.hidden_dim})"
            )
        if self.ffn_dim <= 0:
            raise ValueError(f"ffn_dim must be positive, got {self.ffn_dim}")
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.native_context <= 0:
            raise ValueError(
                f"native_context must be positive, got {self.native_context}"
            )
        if self.rope_extrapolation_max < self.native_context:
            raise ValueError(
                f"rope_extrapolation_max ({self.rope_extrapolation_max}) "
                f"< native_context ({self.native_context})"
            )
        if self.attn_type not in ("gqa", "mla"):
            raise ValueError(
                f"attn_type must be 'gqa' or 'mla', got {self.attn_type!r}"
            )
        if not self.swa_layer_buckets:
            raise ValueError("swa_layer_buckets must be non-empty")

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "Base1BConfig":
        """从 configs/base_1b.json 加载（自动跳过 _comment / _special_tokens 等元数据字段）。

        Raises:
            FileNotFoundError: 文件不存在
            json.JSONDecodeError: JSON 格式错误
            TypeError: 字段类型不匹配
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            data: dict[str, Any] = json.load(f)

        # 取 dataclass 字段名作为白名单（只保留已知字段，过滤掉
        # base_1b.json 里的 vocab_breakdown / _special_tokens 等元数据）
        valid_fields = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_fields}

        # ===== 补默认字段（base_1b.json 没写的）=====
        defaults: dict[str, Any] = {
            "mla_dynamic_compression": [(2048, 64), (8192, 128)],
            "swa_layer_buckets": [(0, 20, 4096), (20, 26, None)],
            "attn_type": "gqa",
            "head_dim": filtered["hidden_dim"] // filtered["num_query_heads"],
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": False,
            "bias": False,
            "dropout": 0.0,
        }
        for k, v in defaults.items():
            filtered.setdefault(k, v)

        # ===== JSON list → tuple of tuples（dataclass 字段声明为 tuple）=====
        if "swa_layer_buckets" in filtered:
            filtered["swa_layer_buckets"] = [
                tuple(item) for item in filtered["swa_layer_buckets"]
            ]
        if "mla_dynamic_compression" in filtered:
            filtered["mla_dynamic_compression"] = [
                tuple(item) for item in filtered["mla_dynamic_compression"]
            ]

        return cls(**filtered)


def make_attention_for_layer(
    layer_idx: int,
    config: Base1BConfig,
    swa_window_size: Optional[int],
    rope: Optional[RotaryEmbedding] = None,
) -> nn.Module:
    """根据 config + layer_idx 构造合适的 attention 模块。

    Args:
        layer_idx: 当前层索引（0 ~ num_layers-1）。
        config: 全局配置。
        swa_window_size: 当前层 SWA window size（None = global）。
        rope: 共享的 RotaryEmbedding 实例（跨层复用 cos/sin 缓存）。

    Returns:
        nn.Module：GroupedQueryAttention 或 MultiheadLatentAttention 实例。
    """
    if config.attn_type == "gqa":
        return GroupedQueryAttention(
            hidden_dim=config.hidden_dim,
            num_query_heads=config.num_query_heads,
            num_kv_heads=config.num_kv_heads,
            head_dim=config.head_dim,
            max_seq_len=config.rope_extrapolation_max,
            native_ctx=config.native_context,
            rope_theta=config.rope_theta,
            dropout=config.dropout,
            bias=config.bias,
            swa_window_size=swa_window_size,
            rope=rope,
        )
    elif config.attn_type == "mla":
        return MultiheadLatentAttention(
            hidden_dim=config.hidden_dim,
            num_heads=config.num_query_heads,
            head_dim=config.head_dim,
            latent_dim=config.mla_latent_dim,
            max_seq_len=config.rope_extrapolation_max,
            native_ctx=config.native_context,
            rope_theta=config.rope_theta,
            dropout=config.dropout,
            bias=config.bias,
            dynamic_compression=config.mla_dynamic_compression,
            swa_window_size=swa_window_size,
            rope=rope,
        )
    else:
        # 应该被 __post_init__ 拦了，这里 defensive
        raise ValueError(f"Unknown attn_type: {config.attn_type!r}")


def _cache_seq_len(past_key_values: tuple) -> int:
    """从 past_key_values 推断已缓存 token 数（逐层缓存格式不同）。

    - GQA：`(k, v)`，k/v (B, H_kv, past_len, D_h) → past_len 在 dim 2
    - MLA：latent `c`，shape (B, past_len, latent_dim) → past_len 在 dim 1
    """
    layer0 = past_key_values[0]
    if isinstance(layer0, tuple):
        return layer0[0].shape[2]
    return layer0.shape[1]


class Transformer1B(nn.Module):
    """1B 稠密 Transformer 主类（26 层）。

    结构：
        input_ids → embed_tokens
                  → 26 × TransformerBlock
                  → final_norm
                  → lm_head
                  → logits

    Args:
        config: Base1BConfig 实例。
    """

    def __init__(self, config: Base1BConfig) -> None:
        super().__init__()
        self.config = config

        # ===== SWA 分层配置 =====
        self.swa_config = LayeredHybridSWA(config.swa_layer_buckets)
        if self.swa_config.total_layers != config.num_layers:
            raise ValueError(
                f"swa_layer_buckets covers {self.swa_config.total_layers} layers, "
                f"but num_layers = {config.num_layers}"
            )

        # ===== Token embedding =====
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_dim
        )

        # ===== 共享 RoPE（26 层复用同一份 cos/sin 缓存，省 ~437MB 常驻显存）=====
        self.rope = RotaryEmbedding(
            head_dim=config.head_dim,
            max_seq_len=config.rope_extrapolation_max,
            native_ctx=config.native_context,
            theta=config.rope_theta,
        )

        # ===== 26 TransformerBlock =====
        self.blocks = nn.ModuleList()
        for layer_idx in range(config.num_layers):
            swa_window = self.swa_config.get_window_size(layer_idx)
            attn = make_attention_for_layer(
                layer_idx, config, swa_window, rope=self.rope
            )
            block = TransformerBlock(
                attention=attn,
                hidden_dim=config.hidden_dim,
                ffn_dim=config.ffn_dim,
                rmsnorm_eps=config.rms_norm_eps,
                ffn_bias=config.bias,
            )
            self.blocks.append(block)

        # ===== Final norm =====
        self.final_norm = RMSNorm(config.hidden_dim, eps=config.rms_norm_eps)

        # ===== LM head =====
        self.lm_head = nn.Linear(
            config.hidden_dim, config.vocab_size, bias=config.bias
        )

        # ===== Tie weights（可选，base_1b.json 锁定 false）=====
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        # ===== 初始化参数（PyTorch 默认）=====
        # nn.Embedding / nn.Linear 默认 init 已对 Transformer 训练稳定

    def forward(
        self,
        input_ids: torch.Tensor,  # (B, L)
        attention_mask: Optional[torch.Tensor] = None,  # (B, L) additive
        positions: Optional[torch.Tensor] = None,  # (B, L) or (L,)
        past_key_values: Optional[tuple] = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple]:
        """Forward。

        Args:
            input_ids: (B, L) token id。
            attention_mask: (B, L) 加性 mask（0 / -inf），padding 用。
            positions: RoPE 位置（None 则用 0..L-1；decode 时自动接续 past 长度）。
            past_key_values: decode 增量缓存，长度 num_layers 的 tuple，每层
                GQA 为 (k, v)、MLA 为 latent c（见模块文档 §4）。
                由上一次 forward 的返回值（use_cache=True）给出。
            use_cache: True 时返回 (logits, new_cache)；None 的 past_key_values + True
                即 prefill-with-cache（一次返回全量 KV 供后续 decode）。

        Returns:
            past_key_values 非 None 或 use_cache=True 时返回 (logits, new_cache)；
            否则返回 logits: (B, L, vocab_size)。
        """
        B, L = input_ids.shape

        # ===== Token embedding =====
        x = self.embed_tokens(input_ids)  # (B, L, hidden_dim)

        # ===== RoPE positions（默认 0..L-1）=====
        # 传 (L,) 即可：RoPE 内部按 L 维 gather 并广播到 (B,H,L,D)，比 (B,L) 少一次
        # 高级索引 gather 分配 + 避免 per-batch 重复取值。
        if positions is None:
            if past_key_values is not None:
                # decode：新 token 的绝对位置接续在 past 之后
                positions = torch.arange(
                    _cache_seq_len(past_key_values),
                    _cache_seq_len(past_key_values) + L,
                    device=input_ids.device,
                )
            else:
                positions = torch.arange(L, device=input_ids.device)

        # ===== 26 TransformerBlock =====
        # 注：当前所有 block 内部 SWA window 已在构造时确定，block forward 内部仍可被
        # attn 自己的 swa_window_size 控制 mask
        if past_key_values is not None and len(past_key_values) != len(self.blocks):
            raise ValueError(
                f"past_key_values length {len(past_key_values)} != "
                f"num_layers {len(self.blocks)}"
            )
        want_cache = use_cache or past_key_values is not None
        new_cache = []
        for i, block in enumerate(self.blocks):
            past_kv = past_key_values[i] if past_key_values is not None else None
            out = block(
                x,
                attention_mask=attention_mask,
                positions=positions,
                is_causal=True,
                past_kv=past_kv,
                return_kv=use_cache,
            )
            if want_cache:
                x, kv = out
                new_cache.append(kv)
            else:
                x = out

        # ===== Final norm + LM head =====
        x = self.final_norm(x)
        logits = self.lm_head(x)  # (B, L, vocab_size)

        if want_cache:
            return logits, tuple(new_cache)
        return logits

    def num_parameters(self, only_trainable: bool = True) -> int:
        """统计总参数。"""
        return sum(
            p.numel() for p in self.parameters()
            if (not only_trainable) or p.requires_grad
        )

    def num_parameters_breakdown(self) -> dict[str, int]:
        """分模块统计参数（用于诊断 1B 配置参数分布）。"""
        breakdown: dict[str, int] = {}
        breakdown["embed_tokens"] = self.embed_tokens.weight.numel()
        for i, block in enumerate(self.blocks):
            breakdown[f"block_{i}"] = block.num_parameters()
        breakdown["final_norm"] = self.final_norm.weight.numel()
        breakdown["lm_head"] = self.lm_head.weight.numel()
        breakdown["total"] = self.num_parameters()
        return breakdown

    def extra_repr(self) -> str:
        return (
            f"hidden_dim={self.config.hidden_dim}, "
            f"num_layers={self.config.num_layers}, "
            f"attn_type={self.config.attn_type}, "
            f"vocab_size={self.config.vocab_size}, "
            f"params={self.num_parameters() / 1e9:.2f}B"
        )