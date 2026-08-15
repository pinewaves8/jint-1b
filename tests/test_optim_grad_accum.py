"""Day9 Step 3 —— grad_accum_scheduler 测试。"""

from __future__ import annotations

import pytest
import torch

from src.optim.grad_accum_scheduler import GradAccumScheduler


# ---------- 初始化与校验 ----------


def test_initial_accum_auto():
    """initial_accum_steps=0 → 自动 = target / micro。"""
    sched = GradAccumScheduler(
        target_batch_size=8,
        micro_batch_size=1,
        initial_accum_steps=0,
    )
    assert sched.current_accum == 8


def test_initial_accum_explicit():
    """显式传 initial_accum_steps 应被尊重。"""
    sched = GradAccumScheduler(
        target_batch_size=8,
        micro_batch_size=1,
        initial_accum_steps=4,
    )
    assert sched.current_accum == 4


def test_initial_accum_clamped_to_max():
    """initial_accum > max_accum → clamp 到 max。"""
    sched = GradAccumScheduler(
        target_batch_size=16,
        micro_batch_size=1,
        initial_accum_steps=0,  # auto = 16
        max_accum_steps=8,
    )
    assert sched.current_accum == 8


def test_target_must_be_positive():
    with pytest.raises(ValueError, match="target_batch_size"):
        GradAccumScheduler(target_batch_size=0, micro_batch_size=1)


def test_micro_must_be_positive():
    with pytest.raises(ValueError, match="micro_batch_size"):
        GradAccumScheduler(target_batch_size=8, micro_batch_size=0)


def test_micro_cannot_exceed_target():
    with pytest.raises(ValueError, match="micro_batch_size"):
        GradAccumScheduler(target_batch_size=4, micro_batch_size=8)


def test_invalid_threshold_range():
    """mem_low >= mem_high 应抛错。"""
    with pytest.raises(ValueError, match="mem_low"):
        GradAccumScheduler(
            target_batch_size=8,
            micro_batch_size=1,
            mem_low_threshold=0.9,
            mem_high_threshold=0.6,
        )


def test_threshold_must_be_in_unit_interval():
    with pytest.raises(ValueError):
        GradAccumScheduler(
            target_batch_size=8,
            micro_batch_size=1,
            mem_high_threshold=1.5,
        )


# ---------- maybe_update（CPU 环境）----------


def test_maybe_update_cpu_no_op():
    """CPU 环境（无 CUDA）：maybe_update 不改变 accum。"""
    sched = GradAccumScheduler(
        target_batch_size=8,
        micro_batch_size=1,
        initial_accum_steps=4,
        cooldown_steps=0,  # 关 cooldown 方便测试
    )
    initial = sched.current_accum
    new = sched.maybe_update(0)
    assert new == initial


# ---------- report_oom ----------


def test_report_oom_increases_accum():
    """OOM 后 accum 应增大。"""
    sched = GradAccumScheduler(
        target_batch_size=16,
        micro_batch_size=1,
        initial_accum_steps=4,
        max_accum_steps=32,
    )
    new = sched.report_oom(step=10)
    assert new == 8
    assert sched.oom_count == 1


def test_report_oom_doubles_respects_max():
    """正常翻倍路径下不超过 max_accum_steps。"""
    sched = GradAccumScheduler(
        target_batch_size=32,
        micro_batch_size=1,
        initial_accum_steps=4,
        max_accum_steps=10,
    )
    sched.report_oom(step=0)  # 4 -> 8
    sched.report_oom(step=1)  # 8 -> 10 (clamped to max)
    assert sched.current_accum == 10


def test_report_oom_continues_past_max_as_last_resort():
    """已在 max 且 OOM 持续时，强制 +1（最后手段），可能超过 max。"""
    sched = GradAccumScheduler(
        target_batch_size=8,
        micro_batch_size=1,
        initial_accum_steps=8,  # 直接到 max
        max_accum_steps=8,
    )
    sched.report_oom(step=0)
    # 已达 max → 强制 +1（最后手段，标记训练彻底失败）
    assert sched.current_accum == 9


def test_report_oom_forces_increment_when_clamped():
    """连续 OOM 且已到 max 时仍 +1（避免陷入死锁）。"""
    sched = GradAccumScheduler(
        target_batch_size=8,
        micro_batch_size=1,
        initial_accum_steps=2,
        max_accum_steps=2,
    )
    sched.report_oom(step=0)  # 2*2=4, clamped to 2
    # max=2 阻止翻倍，但强制 +1
    assert sched.current_accum == 3


def test_report_oom_updates_cooldown():
    """OOM 后 _last_adjust_step 应更新，cooldown 内 maybe_update 不动。"""
    sched = GradAccumScheduler(
        target_batch_size=8,
        micro_batch_size=1,
        initial_accum_steps=4,
        cooldown_steps=10,
    )
    sched.report_oom(step=5)
    assert sched.current_accum == 8
    # cooldown 内不动（但 CPU 环境本来就不动，无法验证 cooldown）
    # 至少不应抛错
    sched.maybe_update(6)
    sched.maybe_update(10)


# ---------- effective batch size ----------


def test_effective_batch_size():
    sched = GradAccumScheduler(
        target_batch_size=8,
        micro_batch_size=1,
        initial_accum_steps=8,
    )
    assert sched.get_effective_batch_size() == 8
    sched.report_oom(step=0)
    assert sched.get_effective_batch_size() == sched.current_accum


# ---------- state_dict ----------


def test_state_dict_roundtrip():
    sched = GradAccumScheduler(
        target_batch_size=8,
        micro_batch_size=1,
        initial_accum_steps=4,
    )
    sched.report_oom(step=10)
    sd = sched.state_dict()
    assert sd["current_accum"] == 8
    assert sd["oom_count"] == 1

    # 恢复
    sched2 = GradAccumScheduler(
        target_batch_size=8,
        micro_batch_size=1,
        initial_accum_steps=4,
    )
    sched2.load_state_dict(sd)
    assert sched2.current_accum == 8
    assert sched2.oom_count == 1


def test_reset_returns_to_initial():
    sched = GradAccumScheduler(
        target_batch_size=8,
        micro_batch_size=1,
        initial_accum_steps=4,
    )
    sched.report_oom(step=0)
    assert sched.current_accum == 8
    sched.reset()
    assert sched.current_accum == 4
    assert sched.oom_count == 0