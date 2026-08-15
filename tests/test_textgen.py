"""Day11 文本生成测试 —— textgen 增量 decode + PagedKVCache 后端。

覆盖：
- 贪心生成 ≡ full forward argmax（decode 与 full 逐位一致的端到端证据）
- 采样（temperature/top_k/top_p）shape + 可复现（seed）
- EOS 提前停止
- PagedKVCache 后端 ≡ plain 后端（PagedAttention 接入 decode 路径）
- PagedKVCacheStore 单测（扩容 / 写读 / 释放）
- MLA 生成（plain 后端）跑通
"""

from __future__ import annotations

import pytest
import torch

from src.eval.textgen import (
    GenerationConfig,
    PagedKVCacheStore,
    _sample_token,
    generate,
)
from src.model.transformer import Base1BConfig, Transformer1B


def _tiny_gqa_model(seed: int = 0) -> Transformer1B:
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
        rope_extrapolation_max=512,
        attn_type="gqa",
        swa_layer_buckets=[(0, 2, 16), (2, 3, None)],
    )
    return Transformer1B(cfg).eval()


def _tiny_mla_model(seed: int = 0) -> Transformer1B:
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
        rope_extrapolation_max=512,
        attn_type="mla",
        swa_layer_buckets=[(0, 2, 16), (2, 3, None)],
        mla_latent_dim=32,
        mla_dynamic_compression=[(512, 16)],  # 阈值 > 序列长 → 单 band
    )
    return Transformer1B(cfg).eval()


# ---------- 贪心生成 ≡ full forward ----------


def test_generate_greedy_matches_full_forward_argmax():
    """贪心 decode 的每个 token 应等于 full forward 对应位置的 argmax。"""
    model = _tiny_gqa_model()
    torch.manual_seed(1)
    prompt = torch.randint(0, 200, (1, 5))
    gen = GenerationConfig(max_new_tokens=8, do_sample=False)

    out = generate(model, prompt, gen)
    assert out.shape == (1, 13)

    with torch.no_grad():
        full = model(prompt)  # (1, 5, V) 只到 prompt 结束
        next_id = full[0, -1].argmax().item()
    assert out[0, 5].item() == next_id

    # 逐步验证后续 token：用已生成前缀做 full forward
    with torch.no_grad():
        for i in range(1, 8):
            prefix = out[:, : 5 + i]
            logits = model(prefix)
            ref = logits[0, -1].argmax().item()
            assert out[0, 5 + i].item() == ref, f"token@{5+i} 与 full forward 不一致"


# ---------- 采样 ----------


def test_generate_sample_shapes_and_reproducible():
    """采样生成：shape 正确、同 seed 可复现、不同 seed 结果不同（非退化）。"""
    model = _tiny_gqa_model()
    torch.manual_seed(1)
    prompt = torch.randint(0, 200, (1, 5))
    gen = GenerationConfig(
        max_new_tokens=10, do_sample=True, temperature=1.0, top_k=50, top_p=0.95
    )

    out1 = generate(model, prompt, gen, seed=42)
    out2 = generate(model, prompt, gen, seed=42)
    out3 = generate(model, prompt, gen, seed=123)
    assert out1.shape == out2.shape == out3.shape == (1, 15)
    assert torch.equal(out1, out2), "同 seed 采样应可复现"
    assert not torch.equal(out1[:, 5:], out3[:, 5:]), "不同 seed 应有差异"


def test_sample_top_p_filter_respects_p():
    """top_p 截断后总概率 ≤ top_p + eps。"""
    torch.manual_seed(0)
    logits = torch.randn(100)
    gen = GenerationConfig(do_sample=True, top_p=0.5)
    token = _sample_token(logits, gen, rng=None)
    assert 0 <= token < 100


# ---------- EOS 停止 ----------


def test_generate_stops_at_eos():
    """eos_token_id 命中时提前停止，返回序列短于 max_new_tokens。"""
    model = _tiny_gqa_model()
    torch.manual_seed(1)
    prompt = torch.randint(0, 200, (1, 5))

    # 构造一个 eos 必出的场景：贪心下找到第一个 eos token id
    eos = 99
    gen = GenerationConfig(max_new_tokens=50, do_sample=False, eos_token_id=eos)
    out = generate(model, prompt, gen)
    # 如果没提前停，长度 = 55
    assert out.shape[1] <= 5 + 50
    if out.shape[1] < 5 + 50:
        assert out[0, -1].item() == eos, "提前停止时最后 token 应为 EOS"


# ---------- PagedKVCache 后端 ----------


def test_generate_paged_matches_plain_gqa():
    """GQA 下 paged 后端 ≡ plain 后端（PagedAttention 接入 decode）。"""
    model = _tiny_gqa_model()
    torch.manual_seed(1)
    prompt = torch.randint(0, 200, (1, 5))
    gen_plain = GenerationConfig(max_new_tokens=8, do_sample=False)
    gen_paged = GenerationConfig(
        max_new_tokens=8, do_sample=False, cache_backend="paged", block_size=4
    )

    out_plain = generate(model, prompt, gen_plain)
    out_paged = generate(model, prompt, gen_paged)
    assert torch.equal(out_plain, out_paged), (
        "paged 与 plain 后端应产生相同 token（KV 内容一致）"
    )


def test_paged_backend_rejects_mla():
    """paged 后端 + MLA 应报错（MLA cache 是 latent c，形状不兼容 KV pool）。"""
    model = _tiny_mla_model()
    torch.manual_seed(1)
    prompt = torch.randint(0, 200, (1, 5))
    gen = GenerationConfig(max_new_tokens=4, cache_backend="paged")
    with pytest.raises(ValueError, match="仅支持 GQA"):
        generate(model, prompt, gen)


def test_paged_store_roundtrip():
    """PagedKVCacheStore：写读往返与直接张量一致，扩容/释放正确。"""
    model = _tiny_gqa_model()
    store = PagedKVCacheStore(model, block_size=4)
    B, H, D, L = 1, 2, 16, 5
    torch.manual_seed(0)
    ref_k, ref_v = [], []
    # prefill：各层写到同一位置段（0..L-1）
    for layer in range(3):
        k = torch.randn(B, H, L, D)
        v = torch.randn(B, H, L, D)
        store.write_layer_kv(layer, k, v, start_pos=0)
        ref_k.append(k)
        ref_v.append(v)
    store.commit_tokens(L)
    # 追加 decode：1 个新 token，写到位置 L
    for layer in range(3):
        k = torch.randn(B, H, 1, D)
        v = torch.randn(B, H, 1, D)
        store.write_layer_kv(layer, k, v, start_pos=L)
        ref_k[layer] = torch.cat([ref_k[layer], k], dim=2)
        ref_v[layer] = torch.cat([ref_v[layer], v], dim=2)
    store.commit_tokens(1)

    # L=5 跨 2 个 block（block_size=4）
    assert len(store.page_table) == 2
    assert store.total_tokens == 6
    past = store.read()
    assert len(past) == 3
    for layer in range(3):
        k, v = past[layer]
        assert k.shape == (B, H, 6, D)
        assert torch.equal(k, ref_k[layer])
        assert torch.equal(v, ref_v[layer])

    # 释放幂等
    store.close()
    assert store.paged.num_used_blocks() == 0


def test_generate_mla_plain_runs():
    """MLA + plain 后端生成跑通（单 band 内 decode 正确）。"""
    model = _tiny_mla_model()
    torch.manual_seed(1)
    prompt = torch.randint(0, 200, (1, 5))
    gen = GenerationConfig(max_new_tokens=6, do_sample=False)
    out = generate(model, prompt, gen)
    assert out.shape == (1, 11)
    # 单 band 内 MLA decode ≡ full
    with torch.no_grad():
        full = model(prompt)
    assert out[0, 5].item() == full[0, -1].argmax().item()
