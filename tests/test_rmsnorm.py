"""Day5 RMSNorm 测试 —— Step 1。

覆盖：
- 基础归一化：output RMS ≈ 1，shape 不变
- weight 关闭（=1）时：output ≡ x / RMS(x)
- weight 缩放（=2）时：output ≡ 2 * x / RMS(x)
- BF16 dtype 支持：fp32 内计算 + cast 回原 dtype
- 边界：weight 全 0 时输出 0
- 参数：weight shape 正确（dim,）、无 bias
- 异常：input last dim 不匹配抛错
- 梯度：backward 通过
"""

from __future__ import annotations

import pytest
import torch

from src.model.rmsnorm import RMSNorm


# ---------- 基础 ----------


def test_rmsnorm_basic_normalization():
    """output 的 RMS 应 ≈ 1（dim=-1 上）。"""
    torch.manual_seed(0)
    x = torch.randn(2, 4, 8)
    norm = RMSNorm(8)
    y = norm(x)

    # weight=1 → y = x / RMS(x)
    rms_per_token = y.float().pow(2).mean(dim=-1).sqrt()
    torch.testing.assert_close(
        rms_per_token, torch.ones_like(rms_per_token), rtol=1e-5, atol=1e-6
    )


def test_rmsnorm_shape_preserved():
    """shape 不变。"""
    x = torch.randn(3, 5, 16)
    norm = RMSNorm(16)
    y = norm(x)
    assert y.shape == x.shape


def test_rmsnorm_weight_scale():
    """weight=2 时 output ≡ 2 * x / RMS(x)。"""
    x = torch.randn(2, 8)
    norm = RMSNorm(8)
    with torch.no_grad():
        norm.weight.fill_(2.0)

    y = norm(x)

    rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
    expected = (x.float() * rms * 2.0).to(x.dtype)
    torch.testing.assert_close(y, expected, rtol=1e-5, atol=1e-6)


def test_rmsnorm_weight_zero_output_zero():
    """weight 全 0 → output 全 0（weight 关闭信号通路）。"""
    x = torch.randn(2, 8)
    norm = RMSNorm(8)
    with torch.no_grad():
        norm.weight.zero_()

    y = norm(x)
    assert torch.allclose(y, torch.zeros_like(y))


# ---------- dtype ----------


def test_rmsnorm_bf16_dtype_preserved():
    """BF16 输入 → BF16 输出。"""
    x = torch.randn(2, 8, dtype=torch.bfloat16)
    norm = RMSNorm(8).to(torch.bfloat16)
    y = norm(x)
    assert y.dtype == torch.bfloat16
    # 不应爆 NaN
    assert not torch.isnan(y).any()


def test_rmsnorm_fp16_dtype_preserved():
    """FP16 输入 → FP16 输出。"""
    x = torch.randn(2, 8, dtype=torch.float16)
    norm = RMSNorm(8).to(torch.float16)
    y = norm(x)
    assert y.dtype == torch.float16
    assert not torch.isnan(y).any()


def test_rmsnorm_fp32_default_dtype():
    """默认 FP32。"""
    x = torch.randn(2, 8)
    norm = RMSNorm(8)
    y = norm(x)
    assert y.dtype == torch.float32


# ---------- 参数 ----------


def test_rmsnorm_no_bias():
    """RMSNorm 应无 bias。"""
    norm = RMSNorm(8)
    param_names = [n for n, _ in norm.named_parameters()]
    assert param_names == ["weight"]


def test_rmsnorm_weight_shape():
    """weight shape = (dim,)。"""
    norm = RMSNorm(128)
    assert norm.weight.shape == (128,)


def test_rmsnorm_extra_repr():
    """extra_repr 应包含 dim 和 eps（debug 时有用）。"""
    norm = RMSNorm(64, eps=1e-5)
    s = norm.extra_repr()
    assert "64" in s
    assert "1e-05" in s


# ---------- 异常 ----------


def test_rmsnorm_dim_mismatch_raises():
    """input last dim 不等于 norm.dim 应抛错。"""
    norm = RMSNorm(8)
    x = torch.randn(2, 10)  # last dim = 10, but norm expects 8
    with pytest.raises(ValueError, match="last dim"):
        norm(x)


def test_rmsnorm_invalid_dim_raises():
    """dim <= 0 应抛错。"""
    with pytest.raises(ValueError, match="positive"):
        RMSNorm(0)


# ---------- 梯度 ----------


def test_rmsnorm_backward():
    """backward 通过：weight.grad 正确。"""
    x = torch.randn(2, 8, requires_grad=True)
    norm = RMSNorm(8)
    y = norm(x)
    loss = y.sum()
    loss.backward()

    assert x.grad is not None
    assert norm.weight.grad is not None
    assert norm.weight.grad.shape == (8,)


def test_rmsnorm_3d_input_backward():
    """3D 输入 (B, L, D) 也能 backward。"""
    x = torch.randn(2, 4, 8, requires_grad=True)
    norm = RMSNorm(8)
    y = norm(x)
    y.sum().backward()
    assert x.grad is not None
    assert x.grad.shape == x.shape