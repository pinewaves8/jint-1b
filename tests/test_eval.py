"""Day15 eval 模块测试 —— perplexity + long_context。

覆盖：
- perplexity：单次 forward 与滑动窗口 chunk 一致；与手算 CE 一致；pad 过滤
- long_context：
  - 分块 prefill ≡ 单次全 prefill（GQA 逐位；MLA 单 band）
  - needle-in-haystack harness 在长序列（>16k）跑通、返回结构化结果
  - 机制正确性：chunked_maxdiff ~0
"""

from __future__ import annotations

import math

import pytest
import torch

from src.eval.long_context import (
    needle_in_haystack,
    prefill_chunked,
    prefill_chunked_equals_full,
)
from src.eval.perplexity import perplexity
from src.model.transformer import Base1BConfig, Transformer1B


def _tiny_model(seed: int = 0, attn_type: str = "gqa") -> Transformer1B:
    torch.manual_seed(seed)
    cfg = Base1BConfig(
        hidden_dim=64,
        num_layers=3,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=16,
        ffn_dim=128,
        vocab_size=200,
        native_context=256,
        rope_extrapolation_max=32768,
        attn_type=attn_type,
        swa_layer_buckets=[(0, 2, 4096), (2, 3, None)],
        mla_latent_dim=32,
        mla_dynamic_compression=[(32768, 16)],
    )
    return Transformer1B(cfg).eval()


# ---------- perplexity ----------


def test_perplexity_matches_manual_ce():
    """PPL = exp(手算 mean CE)。"""
    model = _tiny_model()
    torch.manual_seed(1)
    ids = torch.randint(0, 200, (1, 12))
    with torch.no_grad():
        logits = model(ids)
        shift_logits = logits[:, :-1].reshape(-1, logits.size(-1))
        shift_labels = ids[:, 1:].reshape(-1)
        loss = torch.nn.functional.cross_entropy(shift_logits, shift_labels)
    expected = math.exp(loss.item())
    got = perplexity(model, ids)
    assert got == pytest.approx(expected, rel=1e-5)


def test_perplexity_single_and_chunked_agree():
    """chunk_size 分窗口算应等于单次 forward。"""
    model = _tiny_model()
    torch.manual_seed(1)
    ids = torch.randint(0, 200, (1, 17))
    ppl_full = perplexity(model, ids, chunk_size=None)
    ppl_chunk = perplexity(model, ids, chunk_size=8)
    assert ppl_full == pytest.approx(ppl_chunk, rel=1e-4)


def test_perplexity_ignores_pad_tokens():
    """pad（attention_mask=0）位置不计入 PPL。"""
    model = _tiny_model()
    torch.manual_seed(1)
    ids = torch.randint(0, 200, (1, 10))
    mask = torch.ones(1, 10, dtype=torch.long)
    mask[0, -3:] = 0  # 后 3 个 pad
    ppl_masked = perplexity(model, ids, attention_mask=mask)
    # 与截掉 pad 的等价
    ppl_trimmed = perplexity(model, ids[:, :7])
    assert ppl_masked == pytest.approx(ppl_trimmed, rel=1e-4)


def test_perplexity_too_short_raises():
    model = _tiny_model()
    ids = torch.tensor([[5]])
    with pytest.raises(ValueError, match="至少 2"):
        perplexity(model, ids)


# ---------- long_context：分块 prefill 正确性 ----------


@pytest.mark.parametrize("attn_type", ["gqa", "mla"])
def test_prefill_chunked_equals_full(attn_type):
    """分块 prefill ≡ 单次全 prefill（GQA 逐位；MLA 单 band）。"""
    model = _tiny_model(attn_type=attn_type)
    torch.manual_seed(1)
    seq = torch.randint(0, 200, (1, 600))  # 全序列 ≤ 阈值 32768 → 单 band
    ok, maxdiff = prefill_chunked_equals_full(model, seq, chunk_size=100)
    assert ok, f"chunked vs full maxdiff={maxdiff:.3e}"
    assert maxdiff < 1e-4


def test_prefill_chunked_negative_chunk_raises():
    model = _tiny_model()
    seq = torch.randint(0, 200, (1, 10))
    with pytest.raises(ValueError, match="chunk_size"):
        prefill_chunked(model, seq, chunk_size=0)


# ---------- long_context：needle-in-haystack ----------


def test_needle_in_haystack_16k_runs_gqa():
    """16k 上下文：harness 跑通，分块 prefill 机制正确（maxdiff ~0）。"""
    model = _tiny_model(attn_type="gqa")
    res = needle_in_haystack(
        model,
        ctx_len=16384,
        needle_pos=14000,
        needle_token=123,
        filler_token=7,
        chunk_size=2048,
    )
    assert res.ctx_len == 16384
    assert res.needle_pos == 14000
    assert res.query_pos == 16383
    assert res.pred_token is not None
    assert 0.0 <= res.needle_prob <= 1.0
    # 机制正确性：分块 prefill 与单次全 prefill 一致（单次 16k 内存可行）
    assert res.chunked_maxdiff is not None
    assert res.chunked_maxdiff < 1e-4


def test_needle_in_haystack_32k_runs_gqa():
    """32k 上下文（CLAUDE.md 外推目标）：harness 不炸，结果结构完整。"""
    model = _tiny_model(attn_type="gqa")
    res = needle_in_haystack(
        model,
        ctx_len=32768,
        needle_pos=28000,
        needle_token=123,
        filler_token=7,
        chunk_size=4096,
    )
    assert res.ctx_len == 32768
    assert res.needle_pos == 28000
    # 单次 32k prefill 内存超限 → chunked_maxdiff 应为 None（跳过），不算失败
    assert res.needle_prob >= 0.0


def test_needle_invalid_position_raises():
    model = _tiny_model()
    with pytest.raises(ValueError, match="needle_pos"):
        needle_in_haystack(
            model, ctx_len=100, needle_pos=0, needle_token=5, filler_token=1
        )
    with pytest.raises(ValueError, match="needle_pos"):
        needle_in_haystack(
            model, ctx_len=100, needle_pos=99, needle_token=5, filler_token=1
        )
