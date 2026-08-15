"""Day5 SwiGLU 测试 —— Step 3。

覆盖：
- 基础 forward：shape (..., D) → (..., D)
- 无 bias：w_gate_up/w_down.bias 全部 None
- 默认配置（CLAUDE.md 锁定）：hidden=2048, intermediate=8704
- 数值正确性：silu(gate) * up @ w_down，与手算公式一致
- dtype：BF16/FP32 支持
- 异常：input last dim 不匹配、dim <= 0
- 梯度：backward 通过
- 参数量：D*F*3 = 2048*8704*3 ≈ 53.5M
- gate/up 融合布局：w_gate_up.weight 前 F 行 = gate，后 F 行 = up
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from src.model.swiglu import SwiGLU


# ---------- 基础 ----------


def test_swiglu_basic_shape():
    """基础：x (B, D) → (B, D)。"""
    swiglu = SwiGLU(hidden_dim=64, intermediate_dim=256)
    x = torch.randn(2, 64)
    y = swiglu(x)
    assert y.shape == (2, 64)


def test_swiglu_3d_input():
    """3D 输入 (B, L, D)。"""
    swiglu = SwiGLU(hidden_dim=128, intermediate_dim=512)
    x = torch.randn(2, 16, 128)
    y = swiglu(x)
    assert y.shape == (2, 16, 128)


def test_swiglu_4d_input():
    """4D 输入（与 attention 输出对齐）。"""
    swiglu = SwiGLU(hidden_dim=128, intermediate_dim=512)
    x = torch.randn(2, 4, 16, 128)
    y = swiglu(x)
    assert y.shape == (2, 4, 16, 128)


# ---------- 无 bias ----------


def test_swiglu_no_bias_default():
    """默认 bias=False：两个 Linear 全部无 bias。"""
    swiglu = SwiGLU(hidden_dim=64, intermediate_dim=256)
    assert swiglu.w_gate_up.bias is None
    assert swiglu.w_down.bias is None


def test_swiglu_with_bias_when_requested():
    """显式 bias=True：两个 Linear 全部有 bias（验证参数传递正确）。"""
    swiglu = SwiGLU(hidden_dim=64, intermediate_dim=256, bias=True)
    assert swiglu.w_gate_up.bias is not None
    assert swiglu.w_down.bias is not None


def test_swiglu_param_count():
    """参数数量：D*F*3（无 bias）。"""
    D, F = 2048, 8704
    swiglu = SwiGLU(hidden_dim=D, intermediate_dim=F)
    n_params = sum(p.numel() for p in swiglu.parameters())
    # gate + up + down = D*F + D*F + F*D = 3*D*F
    expected = 3 * D * F
    assert n_params == expected


def test_swiglu_param_count_with_bias():
    """bias=True 时参数数量：3*D*F + (2*F + D) — bias shape = out_features。"""
    D, F_dim = 64, 256
    swiglu = SwiGLU(hidden_dim=D, intermediate_dim=F_dim, bias=True)
    n_params = sum(p.numel() for p in swiglu.parameters())
    # 3 weight matrices + bias for gate (F) + up (F) + down (D)
    expected = 3 * D * F_dim + (2 * F_dim + D)
    assert n_params == expected


# ---------- 数值正确性 ----------


def test_swiglu_formula_correctness():
    """output = silu(x @ W_gate.T + b_gate) * (x @ W_up.T + b_up) @ W_down.T + b_down。"""
    torch.manual_seed(0)
    D, F_dim = 8, 16  # F_dim not F (avoid shadowing torch.nn.functional)
    x = torch.randn(2, D)

    swiglu = SwiGLU(hidden_dim=D, intermediate_dim=F_dim, bias=False)
    with torch.no_grad():
        # 自己构造 weight：w_gate_up.weight 前 F 行 = gate，后 F 行 = up
        swiglu.w_gate_up.weight[:F_dim].copy_(torch.randn(F_dim, D) * 0.1)
        swiglu.w_gate_up.weight[F_dim:].copy_(torch.randn(F_dim, D) * 0.1)
        swiglu.w_down.weight.copy_(torch.randn(D, F_dim) * 0.1)

    y_actual = swiglu(x)

    # 手算
    gate = torch.nn.functional.silu(x @ swiglu.w_gate_up.weight[:F_dim].T)
    up = x @ swiglu.w_gate_up.weight[F_dim:].T
    y_expected = (gate * up) @ swiglu.w_down.weight.T

    torch.testing.assert_close(y_actual, y_expected, rtol=1e-5, atol=1e-6)


def test_swiglu_with_bias_formula():
    """带 bias 时公式一致。"""
    torch.manual_seed(0)
    D, F_dim = 8, 16
    x = torch.randn(2, D)

    swiglu = SwiGLU(hidden_dim=D, intermediate_dim=F_dim, bias=True)
    y_actual = swiglu(x)

    gate_up = x @ swiglu.w_gate_up.weight.T + swiglu.w_gate_up.bias
    gate, up = gate_up.chunk(2, dim=-1)
    y_expected = (torch.nn.functional.silu(gate) * up) @ swiglu.w_down.weight.T + swiglu.w_down.bias

    torch.testing.assert_close(y_actual, y_expected, rtol=1e-5, atol=1e-6)


# ---------- dtype ----------


def test_swiglu_bf16():
    """BF16 输入 → BF16 输出。"""
    swiglu = SwiGLU(hidden_dim=64, intermediate_dim=256).to(torch.bfloat16)
    x = torch.randn(2, 64, dtype=torch.bfloat16)
    y = swiglu(x)
    assert y.dtype == torch.bfloat16
    assert not torch.isnan(y).any()


def test_swiglu_fp32_default():
    """默认 FP32。"""
    swiglu = SwiGLU(hidden_dim=64, intermediate_dim=256)
    x = torch.randn(2, 64)
    y = swiglu(x)
    assert y.dtype == torch.float32


# ---------- 异常 ----------


def test_swiglu_dim_mismatch_raises():
    """input last dim 不等于 hidden_dim 应抛错。"""
    swiglu = SwiGLU(hidden_dim=64, intermediate_dim=256)
    x = torch.randn(2, 100)
    with pytest.raises(ValueError, match="last dim"):
        swiglu(x)


def test_swiglu_invalid_dim_raises():
    """dim <= 0 应抛错。"""
    with pytest.raises(ValueError, match="positive"):
        SwiGLU(hidden_dim=0, intermediate_dim=256)


# ---------- 梯度 ----------


def test_swiglu_backward():
    """backward 通过：两个 weight.grad 形状正确。"""
    swiglu = SwiGLU(hidden_dim=32, intermediate_dim=128)
    x = torch.randn(2, 32, requires_grad=True)
    y = swiglu(x)
    y.sum().backward()

    assert x.grad is not None
    assert swiglu.w_gate_up.weight.grad is not None
    assert swiglu.w_down.weight.grad is not None
    assert swiglu.w_gate_up.weight.grad.shape == (256, 32)


def test_swiglu_extra_repr():
    """extra_repr 包含关键信息。"""
    swiglu = SwiGLU(hidden_dim=2048, intermediate_dim=8704)
    s = swiglu.extra_repr()
    assert "2048" in s
    assert "8704" in s
    assert "bias=False" in s


# ---------- CLAUDE.md 配置 ----------


def test_swiglu_claude_md_config():
    """CLAUDE.md 锁定的 1B 配置：hidden=2048, intermediate=8704 无 bias 可构造。"""
    swiglu = SwiGLU(hidden_dim=2048, intermediate_dim=8704)
    assert swiglu.hidden_dim == 2048
    assert swiglu.intermediate_dim == 8704
    assert swiglu.w_gate_up.bias is None
    # 参数量检查：3 * 2048 * 8704 = 53,510,144
    assert sum(p.numel() for p in swiglu.parameters()) == 3 * 2048 * 8704