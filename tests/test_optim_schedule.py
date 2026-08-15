"""Day9 schedule 测试 —— CosineWarmupScheduler。"""

from __future__ import annotations

import math

import pytest
import torch

from src.optim.schedule import CosineWarmupScheduler, _cosine_warmup_lambda


def _make_optimizer(lr: float = 1.0):
    """构造一个简单的 SGD 优化器（只为测试 scheduler）。"""
    p = torch.nn.Parameter(torch.randn(2, 3))
    return torch.optim.SGD([p], lr=lr), p


# ---------- Lambda 函数 ----------


def test_lambda_warmup_phase():
    """warmup 阶段：lr 从 0 线性增到 1。"""
    for step in [0, 250, 500, 999]:
        mult = _cosine_warmup_lambda(step, warmup_steps=1000, total_steps=10000, min_lr_ratio=0.1)
        expected = step / 1000
        assert abs(mult - expected) < 1e-5, f"step={step} got {mult}"


def test_lambda_warmup_step_zero():
    """step=0 时 multiplier=0（lr=0）。"""
    mult = _cosine_warmup_lambda(0, 1000, 10000, 0.1)
    assert mult == 0.0


def test_lambda_cosine_anneal_start():
    """warmup 结束（step=warmup_steps）时 multiplier=1。"""
    mult = _cosine_warmup_lambda(1000, 1000, 10000, 0.1)
    assert abs(mult - 1.0) < 1e-5


def test_lambda_cosine_anneal_midpoint():
    """cosine 中点（half way through annealing）时 multiplier ≈ (1 + min_lr) / 2。"""
    warmup, total = 1000, 10000
    mid = (warmup + total) // 2  # = 5500
    progress = (mid - warmup) / (total - warmup)
    expected = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
    mult = _cosine_warmup_lambda(mid, warmup, total, 0.1)
    assert abs(mult - expected) < 1e-5


def test_lambda_cosine_anneal_end():
    """cosine 结束时（step=total_steps）multiplier=min_lr_ratio。"""
    mult = _cosine_warmup_lambda(10000, 1000, 10000, 0.1)
    assert abs(mult - 0.1) < 1e-5


def test_lambda_after_total_steps_holds_min():
    """total_steps 之后保持 min_lr_ratio。"""
    for step in [10001, 50000, 1_000_000]:
        mult = _cosine_warmup_lambda(step, 1000, 10000, 0.1)
        assert mult == 0.1


# ---------- CosineWarmupScheduler 类 ----------


def test_scheduler_initial_lr_is_zero():
    """scheduler 初始化后立即 step() 一次（推到 step=1），lr 接近 0（warmup 开始）。"""
    optimizer, _ = _make_optimizer(lr=2e-4)
    scheduler = CosineWarmupScheduler(
        optimizer, warmup_steps=1000, total_steps=10000,
        peak_lr=2e-4, min_lr_ratio=0.1,
    )
    # current_step=0, lambda 返回 0/1000 = 0
    lr = scheduler.get_lr()
    assert lr == pytest.approx(0.0, abs=1e-7)


def test_scheduler_lr_matches_peak_at_warmup_end():
    """warmup 结束时（step=1000）lr=peak_lr。"""
    optimizer, _ = _make_optimizer(lr=2e-4)
    scheduler = CosineWarmupScheduler(
        optimizer, warmup_steps=1000, total_steps=10000,
        peak_lr=2e-4, min_lr_ratio=0.1,
    )
    for _ in range(1000):
        scheduler.step()
    lr = scheduler.get_lr()
    assert abs(lr - 2e-4) < 1e-7


def test_scheduler_lr_at_total_steps_equals_min():
    """total_steps 时 lr=peak_lr * min_lr_ratio。"""
    optimizer, _ = _make_optimizer(lr=2e-4)
    scheduler = CosineWarmupScheduler(
        optimizer, warmup_steps=1000, total_steps=10000,
        peak_lr=2e-4, min_lr_ratio=0.1,
    )
    for _ in range(10000):
        scheduler.step()
    lr = scheduler.get_lr()
    assert abs(lr - 2e-5) < 1e-7  # 2e-4 * 0.1


def test_scheduler_lr_after_total_steps_holds():
    """total_steps 之后 lr 保持在 min。"""
    optimizer, _ = _make_optimizer(lr=2e-4)
    scheduler = CosineWarmupScheduler(
        optimizer, warmup_steps=1000, total_steps=10000,
        peak_lr=2e-4, min_lr_ratio=0.1,
    )
    for _ in range(15000):
        scheduler.step()
    lr = scheduler.get_lr()
    assert abs(lr - 2e-5) < 1e-7


def test_scheduler_step_increments_current_step():
    """scheduler.step() 应推进 current_step 计数。"""
    optimizer, _ = _make_optimizer()
    scheduler = CosineWarmupScheduler(optimizer, 10, 100, 1.0, 0.1)
    initial = scheduler.current_step
    scheduler.step()
    assert scheduler.current_step == initial + 1


def test_scheduler_get_last_lr_returns_list():
    """get_last_lr() 应返回 list（per param_group）。"""
    optimizer, _ = _make_optimizer()
    scheduler = CosineWarmupScheduler(optimizer, 10, 100, 1.0, 0.1)
    lr_list = scheduler.get_last_lr()
    assert isinstance(lr_list, list)
    assert len(lr_list) == 1


def test_scheduler_multiple_param_groups():
    """多个 param_group 时每个 group 都有独立 lr。"""
    p1 = torch.nn.Parameter(torch.randn(2))
    p2 = torch.nn.Parameter(torch.randn(2))
    optimizer = torch.optim.SGD([
        {"params": [p1], "lr": 1e-3},
        {"params": [p2], "lr": 5e-4},
    ])
    scheduler = CosineWarmupScheduler(
        optimizer, warmup_steps=10, total_steps=100,
        peak_lr=2e-4, min_lr_ratio=0.1,
    )
    # 当前 step=0（warmup 开始），每个 group 的 lr 应该是 base_lr * 0/10 = 0
    lrs = scheduler.get_last_lr()
    # base_lrs 是初始化时的 lr（1e-3, 5e-4）
    # 但调度器按 lambda 缩放（lambda=0 → 0）
    # 所以实际 lr = base_lr * lambda = 0
    # 等等，LambdaLR 实际是 lr = base_lr * lambda(0) = 0
    assert lrs[0] == pytest.approx(0.0, abs=1e-9)
    assert lrs[1] == pytest.approx(0.0, abs=1e-9)


def test_scheduler_validation():
    """无效参数应抛 ValueError。"""
    optimizer, _ = _make_optimizer()
    with pytest.raises(ValueError, match="warmup_steps"):
        CosineWarmupScheduler(optimizer, -1, 100, 1.0, 0.1)
    with pytest.raises(ValueError, match="total_steps"):
        CosineWarmupScheduler(optimizer, 100, 50, 1.0, 0.1)
    with pytest.raises(ValueError, match="peak_lr"):
        CosineWarmupScheduler(optimizer, 10, 100, -1.0, 0.1)
    with pytest.raises(ValueError, match="min_lr_ratio"):
        CosineWarmupScheduler(optimizer, 10, 100, 1.0, 1.5)
    with pytest.raises(ValueError, match="min_lr_ratio"):
        CosineWarmupScheduler(optimizer, 10, 100, 1.0, -0.1)


def test_scheduler_state_dict_roundtrip():
    """state_dict + load_state_dict 应能完整恢复。"""
    optimizer, _ = _make_optimizer(lr=2e-4)
    scheduler = CosineWarmupScheduler(
        optimizer, warmup_steps=100, total_steps=1000,
        peak_lr=2e-4, min_lr_ratio=0.1,
    )
    # 推 500 步
    for _ in range(500):
        scheduler.step()
    lr_before = scheduler.get_lr()

    # 保存
    state = scheduler.state_dict()

    # 恢复（新的 optimizer + scheduler）
    optimizer2, _ = _make_optimizer(lr=2e-4)
    scheduler2 = CosineWarmupScheduler(
        optimizer2, warmup_steps=100, total_steps=1000,
        peak_lr=2e-4, min_lr_ratio=0.1,
    )
    scheduler2.load_state_dict(state)

    assert scheduler2.current_step == 500
    lr_after = scheduler2.get_lr()
    # fp32 cosine 计算可能有 1e-6 级别误差
    assert abs(lr_after - lr_before) < 1e-5


def test_scheduler_resume_not_off_by_one():
    """断点续训不应比真实步数快一步（回归：重建 LambdaLR 会 last_epoch+1）。"""
    optimizer, _ = _make_optimizer(lr=2e-4)
    sched = CosineWarmupScheduler(
        optimizer, warmup_steps=100, total_steps=1000,
        peak_lr=2e-4, min_lr_ratio=0.1,
    )
    for _ in range(500):
        sched.step()
    state = sched.state_dict()

    # 原调度器继续走 1 步（这是 resume 后的「正确」参照）
    sched.step()
    lr_expected = sched.get_lr()

    # 恢复调度器也从 target=500 走 1 步，lr 必须与上面完全一致
    optimizer2, _ = _make_optimizer(lr=2e-4)
    sched2 = CosineWarmupScheduler(
        optimizer2, warmup_steps=100, total_steps=1000,
        peak_lr=2e-4, min_lr_ratio=0.1,
    )
    sched2.load_state_dict(state)
    assert sched2.current_step == 500
    sched2.step()
    assert sched2.current_step == 501
    # 相同步数下 lr 应逐位一致（同一 lambda 函数、同一输入）
    assert abs(sched2.get_lr() - lr_expected) < 1e-15, (
        f"resume stepped lr {sched2.get_lr():.3e} != expected {lr_expected:.3e}"
    )


def test_scheduler_load_state_dict_mismatch_warmup_raises():
    """load_state_dict 时 warmup_steps 不匹配应抛错。"""
    optimizer, _ = _make_optimizer()
    scheduler = CosineWarmupScheduler(optimizer, 100, 1000, 1.0, 0.1)
    state = scheduler.state_dict()

    optimizer2, _ = _make_optimizer()
    scheduler2 = CosineWarmupScheduler(optimizer2, 200, 1000, 1.0, 0.1)
    with pytest.raises(ValueError, match="warmup_steps"):
        scheduler2.load_state_dict(state)