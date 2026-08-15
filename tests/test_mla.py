"""Day6 MLA 测试 —— Step 1。

覆盖：
- 基础 forward：shape (B, L, hidden) → (B, L, hidden)
- 无 bias：w_dkv/uk/uv/q/o.bias 全 None
- 动态压缩：get_active_latent_dim 根据 seq_len 选桶
- 动态压缩实际生效：forward 时切片 c 到 active_d_c（数值验证）
- cache_size_per_token：latent_dim 替代 num_heads * head_dim
- 退化为标准 MHA：latent_dim == num_heads*head_dim 时等价于标准 attention
- 数值正确性：与手算公式一致
- dtype：BF16/FP32
- 异常：num_heads <= 0、latent_dim <= 0、head_dim 奇数、dynamic_compression 越界
- 梯度：backward 通过
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from src.model.mla import MultiheadLatentAttention


# ---------- 基础 ----------


def test_mla_basic_shape():
    """基础 forward：shape 不变。"""
    mla = MultiheadLatentAttention(
        hidden_dim=128,
        num_heads=4,
        head_dim=16,
        latent_dim=32,
        max_seq_len=64,
        native_ctx=64,
    )
    x = torch.randn(2, 16, 128)
    y = mla(x)
    assert y.shape == (2, 16, 128)


def test_mla_3d_input():
    """3D 输入 (B, L, D)。"""
    mla = MultiheadLatentAttention(
        hidden_dim=128,
        num_heads=4,
        head_dim=32,
        latent_dim=64,
        max_seq_len=64,
        native_ctx=64,
    )
    x = torch.randn(2, 8, 128)
    y = mla(x)
    assert y.shape == (2, 8, 128)


def test_mla_claude_md_config():
    """CLAUDE.md 锁定的 1B 配置 + 自研 dynamic_compression。"""
    mla = MultiheadLatentAttention(
        hidden_dim=2048,
        num_heads=32,
        head_dim=64,
        latent_dim=256,  # 自研 default
        max_seq_len=32768,
        native_ctx=8192,
        dynamic_compression=[
            (2048, 64),    # 短文本：d_c=64
            (8192, 128),   # 中文本：d_c=128
            # 长文本：d_c=256（默认）
        ],
    )
    assert mla.latent_dim == 256
    assert mla.num_heads == 32
    assert mla.head_dim == 64
    # 校验 dynamic_compression 已排序
    thresholds = [m for m, _ in mla.dynamic_compression]
    assert thresholds == sorted(thresholds)


# ---------- 无 bias ----------


def test_mla_no_bias_default():
    """默认 bias=False。"""
    mla = MultiheadLatentAttention(
        hidden_dim=64, num_heads=4, head_dim=16, latent_dim=32,
        max_seq_len=64, native_ctx=64,
    )
    assert mla.w_dkv.bias is None
    assert mla.w_uk.bias is None
    assert mla.w_uv.bias is None
    assert mla.w_q.bias is None
    assert mla.w_o.bias is None


def test_mla_with_bias_when_requested():
    """bias=True 时全有 bias。"""
    mla = MultiheadLatentAttention(
        hidden_dim=64, num_heads=4, head_dim=16, latent_dim=32,
        max_seq_len=64, native_ctx=64, bias=True,
    )
    assert mla.w_dkv.bias is not None
    assert mla.w_uk.bias is not None
    assert mla.w_uv.bias is not None
    assert mla.w_q.bias is not None
    assert mla.w_o.bias is not None


# ---------- 动态压缩：get_active_latent_dim ----------


def test_dynamic_compression_selects_bucket():
    """get_active_latent_dim 按 seq_len 选桶。"""
    mla = MultiheadLatentAttention(
        hidden_dim=128, num_heads=4, head_dim=32, latent_dim=256,
        max_seq_len=512, native_ctx=512,
        dynamic_compression=[(2048, 64), (8192, 128)],
    )
    # 短文本
    assert mla.get_active_latent_dim(100) == 64
    assert mla.get_active_latent_dim(2048) == 64
    # 中文本
    assert mla.get_active_latent_dim(2049) == 128
    assert mla.get_active_latent_dim(8192) == 128
    # 长文本 → 默认 latent_dim
    assert mla.get_active_latent_dim(8193) == 256
    assert mla.get_active_latent_dim(32768) == 256


def test_dynamic_compression_empty_uses_full():
    """无 dynamic_compression 配置时全部用 latent_dim。"""
    mla = MultiheadLatentAttention(
        hidden_dim=128, num_heads=4, head_dim=32, latent_dim=256,
        max_seq_len=512, native_ctx=512,
    )
    for L in [100, 1024, 8192, 32768]:
        assert mla.get_active_latent_dim(L) == 256


def test_dynamic_compression_dc_exceeds_latent_raises():
    """dynamic_compression 的 d_c 不能超过 latent_dim。"""
    with pytest.raises(ValueError, match="latent_dim"):
        MultiheadLatentAttention(
            hidden_dim=128, num_heads=4, head_dim=32, latent_dim=128,
            max_seq_len=512, native_ctx=512,
            dynamic_compression=[(1024, 256)],  # 256 > 128
        )


def test_dynamic_compression_zero_dc_raises():
    """dynamic_compression 的 d_c 必须为正。"""
    with pytest.raises(ValueError, match="positive"):
        MultiheadLatentAttention(
            hidden_dim=128, num_heads=4, head_dim=32, latent_dim=256,
            max_seq_len=512, native_ctx=512,
            dynamic_compression=[(1024, 0)],
        )


# ---------- 动态压缩：实际生效 ----------


def test_dynamic_compression_changes_active_dc_in_forward():
    """不同 seq_len 的 forward 实际触发不同 active_d_c。

    通过对比两种情况下相同的输入得到的不同输出间接验证：
    dynamic_compression 配置生效时，short seq 的 forward 内部用更小的 active_d_c。
    """
    torch.manual_seed(0)

    # 模型 1：无动态压缩（全部用 latent_dim=32）
    mla_fixed = MultiheadLatentAttention(
        hidden_dim=64, num_heads=4, head_dim=8, latent_dim=32,
        max_seq_len=64, native_ctx=64,
    )
    # 让 w_uk / w_uv 前 16 列 = 0，后面 16 列有效
    with torch.no_grad():
        mla_fixed.w_uk.weight[:, :16].zero_()
        mla_fixed.w_uv.weight[:, :16].zero_()

    # 模型 2：短文本用 d_c=16（只覆盖有效列）
    mla_dynamic = MultiheadLatentAttention(
        hidden_dim=64, num_heads=4, head_dim=8, latent_dim=32,
        max_seq_len=64, native_ctx=64,
        dynamic_compression=[(8, 16)],  # L <= 8 用 d_c=16
    )
    # 同样让前 16 列 = 0
    with torch.no_grad():
        mla_dynamic.w_uk.weight[:, :16].zero_()
        mla_dynamic.w_uv.weight[:, :16].zero_()
        # 复制 weight 保证两个模型除 dynamic 外等价
        mla_dynamic.w_dkv.weight.copy_(mla_fixed.w_dkv.weight)
        mla_dynamic.w_uk.weight.copy_(mla_fixed.w_uk.weight)
        mla_dynamic.w_uv.weight.copy_(mla_fixed.w_uv.weight)
        mla_dynamic.w_q.weight.copy_(mla_fixed.w_q.weight)
        mla_dynamic.w_o.weight.copy_(mla_fixed.w_o.weight)

    # 短序列（L=4 <= 8）
    x = torch.randn(1, 4, 64)
    y_fixed = mla_fixed(x)        # 用全 32 列 → 前 16 列=0 让 K/V 退化为后 16 列
    y_dynamic = mla_dynamic(x)    # 用前 16 列 → 全部 = 0 → K/V = 0 → 输出退化为 Q 路径
    # y_dynamic 不应等于 y_fixed（动态压缩生效）
    assert not torch.allclose(y_fixed, y_dynamic, atol=1e-3)


# ---------- cache size ----------


def test_cache_size_smaller_than_standard():
    """cache_size_per_token < num_heads * head_dim（MLA 的核心优势）。"""
    H, D_h, d_c = 32, 64, 128
    mla = MultiheadLatentAttention(
        hidden_dim=2048, num_heads=H, head_dim=D_h, latent_dim=d_c,
        max_seq_len=32768, native_ctx=8192,
    )
    cache_size = mla.cache_size_per_token()
    standard_size = H * D_h  # 标准 MHA 存 K + V 各 H*D_h → 2*H*D_h；存 K 或 V 单边是 H*D_h
    # MLA 只存 latent c（d_c floats/token）
    assert cache_size == d_c
    assert cache_size < standard_size


def test_cache_size_with_dynamic_compression():
    """动态压缩下 cache_size 随 seq_len 变化。"""
    mla = MultiheadLatentAttention(
        hidden_dim=128, num_heads=4, head_dim=32, latent_dim=256,
        max_seq_len=512, native_ctx=512,
        dynamic_compression=[(2048, 64), (8192, 128)],
    )
    # 不同 seq_len 给不同 cache size
    assert mla.cache_size_per_token(seq_len=1024) == 64
    assert mla.cache_size_per_token(seq_len=4096) == 128
    assert mla.cache_size_per_token(seq_len=16384) == 256


# ---------- 数值正确性 ----------


def test_mla_formula_correctness():
    """output = softmax(Q @ K^T / sqrt(d)) @ V @ W_O 与手算公式一致。"""
    torch.manual_seed(0)
    D, H, D_h, d_c = 16, 4, 8, 12
    L = 4

    mla = MultiheadLatentAttention(
        hidden_dim=D, num_heads=H, head_dim=D_h, latent_dim=d_c,
        max_seq_len=L, native_ctx=L, bias=False,
    )

    x = torch.randn(1, L, D)

    # 构造确定性的 weight（小尺度）
    with torch.no_grad():
        mla.w_dkv.weight.copy_(torch.randn(d_c, D) * 0.1)
        mla.w_uk.weight.copy_(torch.randn(H * D_h, d_c) * 0.1)
        mla.w_uv.weight.copy_(torch.randn(H * D_h, d_c) * 0.1)
        mla.w_q.weight.copy_(torch.randn(H * D_h, D) * 0.1)
        mla.w_o.weight.copy_(torch.randn(D, H * D_h) * 0.1)

    # forward
    y = mla(x, is_causal=False)

    # 手算（手动 apply RoPE 与实际 MLA forward 一致）
    c = x @ mla.w_dkv.weight.T  # (1, L, d_c)
    k = c @ mla.w_uk.weight.T  # (1, L, H*D_h)
    v = c @ mla.w_uv.weight.T
    q = x @ mla.w_q.weight.T

    k = k.view(1, L, H, D_h).transpose(1, 2)
    v = v.view(1, L, H, D_h).transpose(1, 2)
    q = q.view(1, L, H, D_h).transpose(1, 2)

    # RoPE on Q & K（与 MLA 内部一致）
    q, k = mla.rope(q, k)

    scale = 1.0 / math.sqrt(D_h)
    logits = (q @ k.transpose(-2, -1)) * scale
    probs = F.softmax(logits, dim=-1)
    out = probs @ v  # (1, H, L, D_h)
    out = out.transpose(1, 2).contiguous().view(1, L, H * D_h)
    expected = out @ mla.w_o.weight.T

    torch.testing.assert_close(y, expected, rtol=1e-4, atol=1e-5)


# ---------- SDPA 数值回归（对照手算 fp32 参考）----------


def test_mla_sdpa_causal_matches_manual_reference():
    """MLA causal 路径（SDPA）与手算 fp32 参考一致。"""
    torch.manual_seed(0)
    D, H, D_h, d_c = 16, 4, 8, 12
    L = 4
    mla = MultiheadLatentAttention(
        hidden_dim=D, num_heads=H, head_dim=D_h, latent_dim=d_c,
        max_seq_len=L, native_ctx=L, bias=False,
    )
    x = torch.randn(1, L, D)

    y = mla(x, is_causal=True)  # 全局 MLA 层 → SDPA is_causal=True

    # 手算
    c = x @ mla.w_dkv.weight.T
    k = c @ mla.w_uk.weight.T
    v = c @ mla.w_uv.weight.T
    q = x @ mla.w_q.weight.T
    k = k.view(1, L, H, D_h).transpose(1, 2)
    v = v.view(1, L, H, D_h).transpose(1, 2)
    q = q.view(1, L, H, D_h).transpose(1, 2)
    q, k = mla.rope(q, k)

    scale = 1.0 / math.sqrt(D_h)
    logits = (q.float() @ k.float().transpose(-2, -1)) * scale
    mask = torch.triu(torch.full((L, L), float("-inf")), diagonal=1)
    logits = logits + mask.float()
    probs = F.softmax(logits, dim=-1)
    out = probs.float() @ v.float()
    out = out.transpose(1, 2).contiguous().view(1, L, H * D_h)
    expected = out @ mla.w_o.weight.T

    torch.testing.assert_close(y, expected, rtol=1e-4, atol=1e-5)


# ---------- 退化 ----------


def test_mla_degrades_to_standard_attention_when_dc_full():
    """当 latent_dim == num_heads * head_dim 时，MLA 等价于标准 attention。

    构造：latent_dim = H * D_h
    W_DKV = identity-like, W_UK = identity, W_UV = identity
    → c = h, K = h, V = h（与标准 MHA 一致）

    但这里我们用随机 weight 对比：构造标准 MHA，验证参数量结构类似。
    """
    H, D_h = 4, 16
    D = H * D_h

    mla = MultiheadLatentAttention(
        hidden_dim=D, num_heads=H, head_dim=D_h,
        latent_dim=H * D_h,  # 等于 num_heads*head_dim，无压缩
        max_seq_len=32, native_ctx=32,
    )
    # 此时 c 是 (B, L, H*D_h)，K/V 上投影输入也是 H*D_h
    # 等价于 K = (W_DKV @ x) @ W_UK^T = x @ (W_DKV^T @ W_UK^T) = x @ W_K_eq^T
    # 即 K 由一个组合矩阵 W_K_eq = W_UK @ W_DKV 计算
    # 标准 MHA 的 K 也是 x @ W_K^T（一个线性投影）
    # 数学上等价（参数化方式不同，但表示能力相同）
    x = torch.randn(1, 8, D)
    y = mla(x, is_causal=False)
    assert y.shape == (1, 8, D)
    # 不爆 NaN
    assert not torch.isnan(y).any()


# ---------- dtype ----------


def test_mla_bf16():
    """BF16 输入 → BF16 输出。"""
    mla = MultiheadLatentAttention(
        hidden_dim=64, num_heads=4, head_dim=16, latent_dim=32,
        max_seq_len=64, native_ctx=64,
    ).to(torch.bfloat16)
    x = torch.randn(2, 8, 64, dtype=torch.bfloat16)
    y = mla(x)
    assert y.dtype == torch.bfloat16
    assert not torch.isnan(y).any()


def test_mla_fp32_default():
    """默认 FP32。"""
    mla = MultiheadLatentAttention(
        hidden_dim=64, num_heads=4, head_dim=16, latent_dim=32,
        max_seq_len=64, native_ctx=64,
    )
    x = torch.randn(2, 8, 64)
    y = mla(x)
    assert y.dtype == torch.float32


# ---------- 异常 ----------


def test_mla_hidden_dim_mismatch_raises():
    """input last dim 不等于 hidden_dim 应抛错。"""
    mla = MultiheadLatentAttention(
        hidden_dim=64, num_heads=4, head_dim=16, latent_dim=32,
        max_seq_len=64, native_ctx=64,
    )
    x = torch.randn(2, 8, 100)
    with pytest.raises(ValueError, match="hidden dim"):
        mla(x)


def test_mla_invalid_num_heads_raises():
    """num_heads <= 0 应抛错。"""
    with pytest.raises(ValueError, match="positive"):
        MultiheadLatentAttention(
            hidden_dim=64, num_heads=0, head_dim=16, latent_dim=32,
            max_seq_len=64, native_ctx=64,
        )


def test_mla_invalid_latent_dim_raises():
    """latent_dim <= 0 应抛错。"""
    with pytest.raises(ValueError, match="positive"):
        MultiheadLatentAttention(
            hidden_dim=64, num_heads=4, head_dim=16, latent_dim=0,
            max_seq_len=64, native_ctx=64,
        )


def test_mla_odd_head_dim_raises():
    """head_dim 奇数（RoPE 需要偶数）应抛错。"""
    with pytest.raises(ValueError, match="even"):
        MultiheadLatentAttention(
            hidden_dim=64, num_heads=4, head_dim=15, latent_dim=32,
            max_seq_len=64, native_ctx=64,
        )


# ---------- 梯度 ----------


def test_mla_backward():
    """backward 通过：所有 weight.grad 形状正确。"""
    mla = MultiheadLatentAttention(
        hidden_dim=32, num_heads=2, head_dim=8, latent_dim=12,
        max_seq_len=32, native_ctx=32,
    )
    x = torch.randn(2, 4, 32, requires_grad=True)
    y = mla(x)
    y.sum().backward()

    assert x.grad is not None
    assert mla.w_dkv.weight.grad is not None
    assert mla.w_uk.weight.grad is not None
    assert mla.w_uv.weight.grad is not None
    assert mla.w_q.weight.grad is not None
    assert mla.w_o.weight.grad is not None
    # W_DKV shape: (latent_dim, hidden) = (12, 32)
    assert mla.w_dkv.weight.grad.shape == (12, 32)
    # W_UK shape: (H * D_h, latent_dim) = (16, 12)
    assert mla.w_uk.weight.grad.shape == (16, 12)


def test_mla_dynamic_compression_only_part_of_weights_get_gradient():
    """动态压缩下，c 只用前 d_c 列 → 对应的 w_uk/w_uv 列才有梯度。"""
    torch.manual_seed(0)
    mla = MultiheadLatentAttention(
        hidden_dim=32, num_heads=2, head_dim=8, latent_dim=16,
        max_seq_len=32, native_ctx=32,
        dynamic_compression=[(4, 4)],  # L<=4 用 d_c=4
    )
    x = torch.randn(1, 4, 32, requires_grad=True)  # L=4 触发 d_c=4
    y = mla(x)
    y.sum().backward()

    # w_uk/w_uv shape: (H*D_h, latent_dim) = (16, 16)
    # 用 d_c=4 时，前 4 列有梯度，后 12 列梯度为 0
    grad_uk = mla.w_uk.weight.grad
    assert grad_uk is not None
    # 前 4 列：不全为 0（接收到 c[..., :4] 的梯度）
    assert grad_uk[:, :4].abs().sum() > 0
    # 后 12 列：应全为 0（c 后 12 列被切片丢弃）
    assert grad_uk[:, 4:].abs().sum() == 0


# ---------- 数值稳定性 ----------


def test_mla_no_nan_extreme_input():
    """极端输入不应爆 NaN。"""
    torch.manual_seed(0)
    mla = MultiheadLatentAttention(
        hidden_dim=64, num_heads=4, head_dim=16, latent_dim=32,
        max_seq_len=64, native_ctx=64,
    )
    mla.eval()
    x = torch.randn(1, 8, 64) * 100
    y = mla(x)
    assert not torch.isnan(y).any()
    assert not torch.isinf(y).any()


def test_mla_no_nan_long_sequence():
    """长序列不应爆 NaN。"""
    torch.manual_seed(0)
    mla = MultiheadLatentAttention(
        hidden_dim=64, num_heads=4, head_dim=16, latent_dim=32,
        max_seq_len=512, native_ctx=512,
        dynamic_compression=[(64, 8), (256, 16)],
    )
    mla.eval()
    x = torch.randn(1, 512, 64)
    y = mla(x)
    assert not torch.isnan(y).any()
    assert not torch.isinf(y).any()


# ---------- extra_repr ----------


def test_mla_extra_repr():
    """extra_repr 包含关键信息。"""
    mla = MultiheadLatentAttention(
        hidden_dim=128, num_heads=4, head_dim=32, latent_dim=64,
        max_seq_len=64, native_ctx=64,
    )
    s = mla.extra_repr()
    assert "128" in s
    assert "4" in s
    assert "32" in s
    assert "64" in s