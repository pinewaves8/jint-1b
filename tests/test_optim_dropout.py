"""Day9 Step 2 —— dropout 测试。"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from src.optim.dropout import (
    AdaptiveDropout,
    attach_dropout_schedule,
    cosine_dropout_schedule,
    linear_dropout_schedule,
    make_cosine_dropout_schedule,
)


# ---------- cosine_dropout_schedule 函数 ----------


def test_cosine_warmup_phase_holds_base():
    """warmup 阶段：保持 base_dropout。"""
    for step in [0, 100, 500, 999]:
        p = cosine_dropout_schedule(step, warmup_steps=1000, total_steps=10000,
                                    base_dropout=0.2, end_dropout=0.05)
        assert p == pytest.approx(0.2, abs=1e-9)


def test_cosine_warmup_end_equals_base():
    """warmup 结束时：仍为 base_dropout（cosine 从 1 开始）。"""
    p = cosine_dropout_schedule(1000, 1000, 10000, 0.2, 0.05)
    assert p == pytest.approx(0.2, abs=1e-6)


def test_cosine_midpoint_interpolates():
    """cosine 中点（progress=0.5）→ end + (base - end) * 0.5。"""
    # cosine_factor at progress=0.5: 0.5*(1+cos(pi/2)) = 0.5
    p = cosine_dropout_schedule(5500, 1000, 10000, 0.2, 0.05)
    expected = 0.05 + (0.2 - 0.05) * 0.5  # = 0.125
    assert p == pytest.approx(expected, abs=1e-5)


def test_cosine_end_equals_end_dropout():
    """total_steps 时：end_dropout。"""
    p = cosine_dropout_schedule(10000, 1000, 10000, 0.2, 0.05)
    assert p == pytest.approx(0.05, abs=1e-6)


def test_cosine_after_total_holds():
    """total_steps 之后保持 end_dropout。"""
    for step in [10001, 100000]:
        p = cosine_dropout_schedule(step, 1000, 10000, 0.2, 0.05)
        assert p == pytest.approx(0.05, abs=1e-9)


def test_cosine_monotonically_decreasing():
    """cosine schedule 单调递减。"""
    prev = 1.0
    for step in range(1000, 10000, 100):
        p = cosine_dropout_schedule(step, 1000, 10000, 0.2, 0.05)
        assert p <= prev + 1e-9
        prev = p


def test_cosine_raises_when_base_less_than_end():
    """base < end 应抛错（语义反）。"""
    with pytest.raises(ValueError, match="base_dropout"):
        cosine_dropout_schedule(0, 0, 100, 0.05, 0.2)


# ---------- linear_dropout_schedule 函数 ----------


def test_linear_warmup_holds_base():
    """warmup 阶段：保持 base。"""
    p = linear_dropout_schedule(500, 1000, 10000, 0.2, 0.05)
    assert p == pytest.approx(0.2, abs=1e-9)


def test_linear_end_equals_end():
    """total_steps：end。"""
    p = linear_dropout_schedule(10000, 1000, 10000, 0.2, 0.05)
    assert p == pytest.approx(0.05, abs=1e-9)


def test_linear_midpoint():
    """linear 中点：base + (end - base) * 0.5。"""
    p = linear_dropout_schedule(5500, 1000, 10000, 0.2, 0.05)
    # progress = (5500 - 1000) / 9000 = 0.5
    expected = 0.2 + (0.05 - 0.2) * 0.5
    assert p == pytest.approx(expected, abs=1e-5)


# ---------- AdaptiveDropout 模块 ----------


def test_adaptive_dropout_eval_passes_through():
    """eval 模式下，无论 dropout 多大，输出 = 输入。"""
    drop = AdaptiveDropout(base_dropout=0.5)
    drop.eval()
    drop.set_dropout(0.9)
    x = torch.randn(10, 20)
    out = drop(x)
    assert torch.equal(out, x)


def test_adaptive_dropout_training_zero_passes_through():
    """training 模式但 p=0：输出 = 输入。"""
    drop = AdaptiveDropout(base_dropout=0.5)
    drop.set_dropout(0.0)
    drop.train()
    x = torch.randn(10, 20)
    out = drop(x)
    assert torch.equal(out, x)


def test_adaptive_dropout_training_nonzero_masks():
    """training 模式 + p>0：期望部分元素被 mask 为 0。"""
    drop = AdaptiveDropout(base_dropout=0.5)
    drop.set_dropout(0.5)
    drop.train()
    x = torch.ones(100, 100)
    out = drop(x)
    # 期望 ~50% 的位置为 0
    zero_frac = (out == 0).float().mean().item()
    assert 0.4 < zero_frac < 0.6


def test_adaptive_dropout_set_get():
    """set_dropout / get_dropout 一致。"""
    drop = AdaptiveDropout()
    drop.set_dropout(0.3)
    assert drop.get_dropout() == 0.3
    drop.set_dropout(0.5)
    assert drop.get_dropout() == 0.5


def test_adaptive_dropout_set_invalid_raises():
    """set_dropout 越界应抛错。"""
    drop = AdaptiveDropout()
    with pytest.raises(ValueError):
        drop.set_dropout(-0.1)
    with pytest.raises(ValueError):
        drop.set_dropout(1.5)


def test_adaptive_dropout_init_invalid_raises():
    """init 时 base/end 越界应抛错。"""
    with pytest.raises(ValueError):
        AdaptiveDropout(base_dropout=1.5)
    with pytest.raises(ValueError):
        AdaptiveDropout(end_dropout=-0.1)


def test_adaptive_dropout_scales_remaining():
    """dropout 后非零元素应是 1/(1-p) 缩放。"""
    drop = AdaptiveDropout()
    drop.set_dropout(0.5)
    drop.train()
    x = torch.ones(10000)  # 10000 个 1，期望 ~5000 个 0 + ~5000 个 2
    out = drop(x)
    # 找出非零元素
    nonzero = out[out != 0]
    if len(nonzero) > 0:
        # 缩放应该是 1/(1-0.5) = 2.0
        assert torch.allclose(nonzero, torch.full_like(nonzero, 2.0), atol=1e-5)


def test_adaptive_dropout_inplace():
    """inplace=True 时输出与输入同一 tensor。"""
    drop = AdaptiveDropout(inplace=True)
    drop.set_dropout(0.3)
    drop.train()
    x = torch.randn(5, 5)
    out = drop(x)
    assert out.data_ptr() == x.data_ptr()


# ---------- attach_dropout_schedule ----------


def test_attach_schedule_updates_all_adaptives():
    """绑定 schedule 后，所有 AdaptiveDropout 子模块应同步更新。"""
    class _M(nn.Module):
        def __init__(self):
            super().__init__()
            self.drop1 = AdaptiveDropout(base_dropout=0.2)
            self.linear = nn.Linear(10, 10)
            self.drop2 = AdaptiveDropout(base_dropout=0.2)
    m = _M()
    sched = attach_dropout_schedule(m, make_cosine_dropout_schedule(
        warmup_steps=10, total_steps=100, base_dropout=0.2, end_dropout=0.05,
    ))
    p = sched(50)
    assert p == m.drop1.get_dropout()
    assert p == m.drop2.get_dropout()
    assert 0.05 < p < 0.2


def test_attach_schedule_ignores_non_adaptive():
    """非 AdaptiveDropout 子模块（如 nn.Dropout）不应被 schedule 改写。"""
    class _M(nn.Module):
        def __init__(self):
            super().__init__()
            self.drop1 = nn.Dropout(p=0.5)  # 不是 AdaptiveDropout
    m = _M()
    # 不应抛错
    sched = attach_dropout_schedule(m, lambda s: 0.3)
    sched(0)
    # nn.Dropout 仍然是 0.5
    assert m.drop1.p == 0.5


def test_attach_schedule_no_adaptive_returns_fn():
    """模型里没有 AdaptiveDropout 时，schedule 函数仍返回。"""
    class _M(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(10, 10)
    m = _M()
    sched = attach_dropout_schedule(m, lambda s: 0.1)
    p = sched(0)
    assert p == 0.1


# ---------- 集成 ----------


def test_make_cosine_dropout_schedule_returns_fn():
    """make_cosine_dropout_schedule 返回可调用对象。"""
    fn = make_cosine_dropout_schedule(100, 1000, 0.2, 0.05)
    assert callable(fn)
    p = fn(500)
    assert 0.05 <= p <= 0.2