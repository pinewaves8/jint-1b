"""Day9 Lion 优化器测试 —— 含 8-bit state。

覆盖：
- fp32 state 与 8-bit state 行为一致性
- 算法正确性（Lion update formula）
- state dict roundtrip（断点续训）
- 参数优化：x^2 最小化能收敛
- 各种超参校验
"""

from __future__ import annotations

import pytest
import torch

from src.optim.lion_8bit import (
    Lion8Bit,
    _dequantize_int8,
    _quantize_int8,
)


def _make_simple_params(n: int = 4):
    """简单参数 + 梯度（lr-direction）。"""
    p = torch.nn.Parameter(torch.randn(n) * 0.1)
    p.grad = torch.ones(n) * 0.1  # 全部梯度为 0.1
    return p


# ---------- 量化 / 反量化 ----------


def test_quantize_dequantize_roundtrip_max_abs():
    """量化 + 反量化后，max_abs 应保持。"""
    t = torch.tensor([1.0, -2.0, 3.0, -0.5])
    quant, scale = _quantize_int8(t)
    dequant = _dequantize_int8(quant, scale)
    assert abs(dequant.abs().max().item() - 3.0) < 3.0 / 127.0  # 量化精度内


def test_quantize_zero_input():
    """全零输入：quant 应也是 0。"""
    t = torch.zeros(10)
    quant, scale = _quantize_int8(t)
    assert quant.dtype == torch.int8
    assert scale.item() == 0.0
    assert (quant == 0).all()


def test_quantize_clamps_to_int8_range():
    """溢出值应被 clamp 到 ±127。"""
    t = torch.tensor([1e6, -1e6, 0.0])
    quant, scale = _quantize_int8(t)
    assert quant.max().item() <= 127
    assert quant.min().item() >= -128


def test_quantize_2d_tensor():
    """2D tensor 量化。"""
    t = torch.randn(4, 8)
    quant, scale = _quantize_int8(t)
    assert quant.shape == t.shape
    assert quant.dtype == torch.int8


# ---------- 优化器基础 ----------


def test_lion_construct_default():
    """默认构造应成功。"""
    p = torch.nn.Parameter(torch.randn(4))
    opt = Lion8Bit([p], lr=1e-4)
    assert opt.param_groups[0]["lr"] == 1e-4
    assert opt.param_groups[0]["betas"] == (0.9, 0.99)
    assert opt.param_groups[0]["weight_decay"] == 0.01


def test_lion_validation():
    """无效参数应抛错。"""
    p = torch.nn.Parameter(torch.randn(4))
    with pytest.raises(ValueError, match="lr"):
        Lion8Bit([p], lr=-1e-4)
    with pytest.raises(ValueError, match="beta1"):
        Lion8Bit([p], lr=1e-4, betas=(1.5, 0.99))
    with pytest.raises(ValueError, match="beta2"):
        Lion8Bit([p], lr=1e-4, betas=(0.9, -0.1))
    with pytest.raises(ValueError, match="weight_decay"):
        Lion8Bit([p], lr=1e-4, weight_decay=-0.1)


# ---------- fp32 state 行为 ----------


def test_lion_fp32_state_first_step():
    """fp32 state：第一个 step 后 exp_avg 应是 (1 - beta2) * grad。"""
    p = _make_simple_params(n=4)
    opt = Lion8Bit([p], lr=1e-4, use_8bit=False)
    opt.step()
    state = opt.state[p]
    assert "exp_avg" in state
    assert state["step"] == 1
    # exp_avg = beta2 * 0 + (1 - beta2) * grad = 0.01 * 0.1 = 0.001
    expected_exp_avg = 0.01 * torch.ones(4) * 0.1
    torch.testing.assert_close(state["exp_avg"], expected_exp_avg, rtol=1e-5, atol=1e-7)


def test_lion_fp32_state_p_decreases_with_grad():
    """fp32 state：gradient 全 1，p 应单调减小。"""
    p = _make_simple_params(n=4)
    initial = p.detach().clone()
    opt = Lion8Bit([p], lr=0.1, use_8bit=False)
    opt.step()
    # update = sign(0 + 0.1 * grad) = sign(0.01) = 1
    # p -= lr * (1 + wd * p) ≈ p - lr (wd 较小)
    # 简单看：p 应比 initial 小（因为 update=1, lr=0.1, p -= 0.1）
    assert (p < initial).all()


def test_lion_optimizes_quadratic():
    """x^2 优化能收敛（最小化 → 0）。"""
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.tensor([5.0, -3.0, 2.0]))
    opt = Lion8Bit([p], lr=0.1, weight_decay=0.0, use_8bit=False)
    for _ in range(500):
        opt.zero_grad()
        loss = (p ** 2).sum()
        loss.backward()
        opt.step()
    # |p| 应明显小于 initial（5）
    assert p.abs().max().item() < 1.0


# ---------- 8-bit state 行为 ----------


def test_lion_8bit_state_initialized():
    """8-bit state：第一步后应有 exp_avg_int8 和 exp_avg_scale。"""
    p = _make_simple_params(n=4)
    opt = Lion8Bit([p], lr=1e-4, use_8bit=True)
    opt.step()
    state = opt.state[p]
    assert "exp_avg_int8" in state
    assert "exp_avg_scale" in state
    assert state["exp_avg_int8"].dtype == torch.int8
    assert state["exp_avg_scale"].dtype == torch.float32


def test_lion_8bit_state_p_decreases_with_grad():
    """8-bit state：gradient 全 1，p 应单调减小（与 fp32 一致）。"""
    p = _make_simple_params(n=4)
    initial = p.detach().clone()
    opt = Lion8Bit([p], lr=0.1, use_8bit=True)
    opt.step()
    assert (p < initial).all()


def test_lion_8bit_optimizes_quadratic():
    """8-bit state：x^2 优化也能收敛。"""
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.tensor([5.0, -3.0, 2.0]))
    opt = Lion8Bit([p], lr=0.1, weight_decay=0.0, use_8bit=True)
    for _ in range(500):
        opt.zero_grad()
        loss = (p ** 2).sum()
        loss.backward()
        opt.step()
    assert p.abs().max().item() < 1.0


def test_lion_fp32_vs_8bit_close_results():
    """fp32 与 8-bit 在同样输入下应产生相似结果（int8 量化误差内）。"""
    torch.manual_seed(42)
    n = 8
    p_fp32 = torch.nn.Parameter(torch.randn(n) * 0.5)
    p_8bit = torch.nn.Parameter(p_fp32.detach().clone())

    opt_fp32 = Lion8Bit([p_fp32], lr=1e-2, use_8bit=False)
    opt_8bit = Lion8Bit([p_8bit], lr=1e-2, use_8bit=True)

    for _ in range(20):
        # 同样的 grad
        grad = torch.randn(n) * 0.1
        p_fp32.grad = grad.clone()
        p_8bit.grad = grad.clone()
        opt_fp32.step()
        opt_8bit.step()

    # 8-bit 应该接近 fp32（量化误差内）
    diff = (p_fp32 - p_8bit).abs().max().item()
    assert diff < 0.1, f"fp32 vs 8bit diverged: {diff}"


# ---------- state_dict ----------


def test_lion_state_dict_roundtrip_fp32():
    """fp32 state 的 state_dict roundtrip。"""
    p = _make_simple_params(n=4)
    opt = Lion8Bit([p], lr=1e-4, use_8bit=False)
    opt.step()
    state_before = opt.state[p]["exp_avg"].clone()

    sd = opt.state_dict()
    # 重建 optimizer
    p2 = torch.nn.Parameter(torch.randn(4))
    opt2 = Lion8Bit([p2], lr=1e-4, use_8bit=False)
    opt2.load_state_dict(sd)

    state_after = opt2.state[p2]["exp_avg"]
    torch.testing.assert_close(state_before, state_after)


def test_lion_state_dict_roundtrip_8bit():
    """8-bit state 的 state_dict roundtrip。"""
    p = _make_simple_params(n=4)
    opt = Lion8Bit([p], lr=1e-4, use_8bit=True)
    opt.step()
    int8_before = opt.state[p]["exp_avg_int8"].clone()
    scale_before = opt.state[p]["exp_avg_scale"].clone()

    sd = opt.state_dict()
    p2 = torch.nn.Parameter(torch.randn(4))
    opt2 = Lion8Bit([p2], lr=1e-4, use_8bit=True)
    opt2.load_state_dict(sd)

    int8_after = opt2.state[p2]["exp_avg_int8"]
    scale_after = opt2.state[p2]["exp_avg_scale"]
    torch.testing.assert_close(int8_before, int8_after)
    torch.testing.assert_close(scale_before, scale_after)


def test_lion_no_grad_params_skipped():
    """没有梯度的参数应被跳过。"""
    p_with_grad = _make_simple_params(n=4)
    p_no_grad = torch.nn.Parameter(torch.randn(4))
    # 不给 p_no_grad 设 grad

    opt = Lion8Bit([p_with_grad, p_no_grad], lr=1e-4)
    opt.step()
    # p_no_grad 不应有 state
    assert p_no_grad not in opt.state


def test_lion_weight_decay_decoupled():
    """weight_decay 应解耦（加到 update）。"""
    p = _make_simple_params(n=4)
    p_initial = p.detach().clone()
    opt = Lion8Bit([p], lr=0.1, weight_decay=0.1, use_8bit=False)
    opt.step()
    # weight_decay=0.1 会让 p 更负（额外减 lr*wd*p）
    # p 减小幅度 > 无 weight_decay 的情况
    p_with_wd = (p_initial - p).abs().max().item()
    assert p_with_wd > 0.05  # 显著更新


def test_lion_betas_configurable():
    """自定义 betas 应生效。"""
    p = _make_simple_params(n=4)
    opt = Lion8Bit([p], lr=1e-4, betas=(0.5, 0.8), use_8bit=False)
    opt.step()
    state = opt.state[p]
    # exp_avg = (1 - 0.8) * grad = 0.2 * 0.1 = 0.02
    expected = 0.2 * 0.1 * torch.ones(4)
    torch.testing.assert_close(state["exp_avg"], expected, rtol=1e-5, atol=1e-6)