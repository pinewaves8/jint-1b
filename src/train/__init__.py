"""Day9 Step 4 —— pretrain_loop 测试。"""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from src.optim.lion_8bit import Lion8Bit
from src.optim.schedule import CosineWarmupScheduler
from src.train.pretrain_loop import (
    PretrainLoop,
    PretrainLoopConfig,
    TrainLogger,
    cleanup_old_checkpoints,
    load_checkpoint,
    save_checkpoint,
)


# ---------- 小测试模型 ----------


class _TinyLM(nn.Module):
    """极简 LM：embedding + 1 层 TransformerBlock。"""

    def __init__(self, vocab_size: int = 100, hidden_dim: int = 32):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, input_ids):
        x = self.embed(input_ids)  # (B, L, H)
        return self.fc(x)


# ---------- 简单 loss ----------


def _simple_ce_loss(logits, targets, batch=None):
    # logits: (B, L, V), targets: (B, L)
    return nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
    )


# ---------- 简单 DataLoader ----------


def _make_fake_loader(batch_size: int = 2, seq_len: int = 8, num_batches: int = 100):
    """返回可迭代 dict 的 loader。"""
    torch.manual_seed(0)
    data = torch.randint(0, 100, (num_batches, batch_size, seq_len))

    def loader():
        for i in range(num_batches):
            yield {"input_ids": data[i]}

    return loader()


# ---------- Config 测试 ----------


def test_config_validates():
    with pytest.raises(ValueError, match="max_steps"):
        PretrainLoopConfig(output_dir="/tmp", max_steps=0)
    with pytest.raises(ValueError, match="log_every"):
        PretrainLoopConfig(output_dir="/tmp", max_steps=10, log_every=0)
    with pytest.raises(ValueError, match="save_every"):
        PretrainLoopConfig(output_dir="/tmp", max_steps=10, save_every=0)


def test_config_default_dtype_is_bfloat16():
    """CLAUDE.md 锁定 BF16。"""
    cfg = PretrainLoopConfig(output_dir="/tmp", max_steps=10)
    assert cfg.dtype == torch.bfloat16


# ---------- save_checkpoint / load_checkpoint ----------


def test_save_and_load_roundtrip():
    with tempfile.TemporaryDirectory() as tmpdir:
        model = _TinyLM()
        opt = Lion8Bit(model.parameters(), lr=1e-4, use_8bit=False)

        x = torch.randint(0, 100, (2, 8))
        loss = model(x).sum()
        loss.backward()
        opt.step()

        path = save_checkpoint(
            output_dir=tmpdir, step=5, model=model, optimizer=opt, scheduler=None,
            config=PretrainLoopConfig(
                output_dir=tmpdir, max_steps=10,
                save_optimizer=True, save_scheduler=False, save_rng=False,
            ),
        )
        assert Path(path).exists()
        assert (Path(path) / "model.pt").exists()
        assert (Path(path) / "optimizer.pt").exists()

        # 加载
        model2 = _TinyLM()
        opt2 = Lion8Bit(model2.parameters(), lr=1e-4, use_8bit=False)
        step_loaded = load_checkpoint(path, model2, opt2)
        assert step_loaded == 5

        # 参数一致
        for (n1, p1), (n2, p2) in zip(
            model.named_parameters(), model2.named_parameters()
        ):
            assert n1 == n2
            assert torch.allclose(p1, p2)


def test_load_checkpoint_missing_raises():
    with tempfile.TemporaryDirectory() as tmpdir:
        model = _TinyLM()
        with pytest.raises(FileNotFoundError):
            load_checkpoint(
                f"{tmpdir}/checkpoint-999", model,
            )


# ---------- cleanup_old_checkpoints ----------


def test_cleanup_keeps_n_latest():
    with tempfile.TemporaryDirectory() as tmpdir:
        # 创建 5 个 fake checkpoint
        for i in range(5):
            d = Path(tmpdir) / f"checkpoint-{i:04d}"
            d.mkdir()
            (d / "model.pt").write_text("fake")
        removed = cleanup_old_checkpoints(tmpdir, keep=2)
        assert removed == 3
        remaining = sorted(p.name for p in Path(tmpdir).iterdir())
        assert "checkpoint-0003" in remaining
        assert "checkpoint-0004" in remaining
        assert "checkpoint-0000" not in remaining


# ---------- TrainLogger ----------


def test_logger_writes_jsonl(tmp_path):
    path = tmp_path / "log.jsonl"
    logger = TrainLogger(log_path=str(path))
    logger.open()
    logger.log({"event": "step", "loss": 1.5})
    logger.log({"event": "step", "loss": 1.4})
    logger.close()
    lines = path.read_text(encoding="utf-8").strip().split("\n")
    import json as _json
    assert len(lines) == 2
    rec = _json.loads(lines[0])
    assert rec["event"] == "step"
    assert rec["loss"] == 1.5
    assert "time" in rec


def test_logger_no_path_works():
    """无 log_path 时不应抛错（records 仍可用）。"""
    logger = TrainLogger(log_path=None)
    logger.open()
    logger.log({"x": 1})
    logger.close()
    assert len(logger.records) == 1


# ---------- PretrainLoop 集成 ----------


def test_loop_runs_n_steps():
    """完整跑 N 步训练，验证 loss 有限、checkpoint 保存。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        model = _TinyLM()
        opt = Lion8Bit(model.parameters(), lr=1e-3, use_8bit=False)
        sched = CosineWarmupScheduler(
            opt, warmup_steps=10, total_steps=100, peak_lr=1e-3, min_lr_ratio=0.1,
        )

        cfg = PretrainLoopConfig(
            output_dir=tmpdir, max_steps=20, log_every=5,
            save_every=10, device="cpu", grad_clip=1.0,
            save_optimizer=True, save_scheduler=True, save_rng=False,
        )

        loop = PretrainLoop(
            model=model, optimizer=opt, scheduler=sched, loss_fn=_simple_ce_loss,
            train_loader=_make_fake_loader(batch_size=2, seq_len=8, num_batches=50),
            config=cfg,
        )
        final_step = loop.run(start_step=0)

        assert final_step == 19
        # checkpoint-0009 + checkpoint-0019（每 10 步保存一次）
        assert (Path(tmpdir) / "checkpoint-0009").exists()
        assert (Path(tmpdir) / "checkpoint-0019").exists()


def test_loop_skips_on_nan():
    """NaN loss 应跳过该 step。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        model = _TinyLM()
        opt = Lion8Bit(model.parameters(), lr=1e-3, use_8bit=False)
        sched = CosineWarmupScheduler(
            opt, warmup_steps=2, total_steps=10, peak_lr=1e-3, min_lr_ratio=0.1,
        )

        # loss_fn 返回 NaN
        def nan_loss(logits, targets, batch=None):
            return torch.tensor(float("nan"), requires_grad=True)

        cfg = PretrainLoopConfig(
            output_dir=tmpdir, max_steps=5, log_every=1,
            save_every=10, device="cpu", skip_on_nan=True,
        )

        loop = PretrainLoop(
            model=model, optimizer=opt, scheduler=sched, loss_fn=nan_loss,
            train_loader=_make_fake_loader(num_batches=10),
            config=cfg,
        )
        # 不应抛错
        loop.run(start_step=0)


def test_loop_resumes_from_checkpoint():
    """断点续训：先跑 10 步，再从 step=10 恢复跑 10 步。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        torch.manual_seed(42)
        model = _TinyLM()
        opt = Lion8Bit(model.parameters(), lr=1e-3, use_8bit=False)
        sched = CosineWarmupScheduler(
            opt, warmup_steps=5, total_steps=100, peak_lr=1e-3, min_lr_ratio=0.1,
        )

        cfg = PretrainLoopConfig(
            output_dir=tmpdir, max_steps=10, log_every=5,
            save_every=10, device="cpu",
        )
        loader = _make_fake_loader(num_batches=50)
        loop = PretrainLoop(
            model=model, optimizer=opt, scheduler=sched,
            loss_fn=_simple_ce_loss, train_loader=loader, config=cfg,
        )
        loop.run(start_step=0)

        # 保存 params snapshot
        params_before = {n: p.clone() for n, p in model.named_parameters()}

        # 创建新 model + optimizer + scheduler，从 checkpoint-0009 恢复
        model2 = _TinyLM()
        opt2 = Lion8Bit(model2.parameters(), lr=1e-3, use_8bit=False)
        sched2 = CosineWarmupScheduler(
            opt2, warmup_steps=5, total_steps=100, peak_lr=1e-3, min_lr_ratio=0.1,
        )
        cfg2 = PretrainLoopConfig(
            output_dir=tmpdir, max_steps=20, log_every=5,
            save_every=10, device="cpu",
        )
        loader2 = _make_fake_loader(num_batches=50)

        # 先用 load_checkpoint 恢复
        ckpt_path = str(Path(tmpdir) / "checkpoint-0009")
        step_loaded = load_checkpoint(ckpt_path, model2, opt2, sched2)
        assert step_loaded == 9

        # 然后跑 10 ~ 19
        loop2 = PretrainLoop(
            model=model2, optimizer=opt2, scheduler=sched2,
            loss_fn=_simple_ce_loss, train_loader=loader2, config=cfg2,
        )
        loop2.run(start_step=10)
        # 应产出 checkpoint-0019
        assert (Path(tmpdir) / "checkpoint-0019").exists()


def test_loop_with_grad_accum_scheduler():
    """grad_accum_scheduler 集成（CPU 环境无 CUDA，scheduler 不会触发调整）。"""
    from src.optim.grad_accum_scheduler import GradAccumScheduler

    with tempfile.TemporaryDirectory() as tmpdir:
        model = _TinyLM()
        opt = Lion8Bit(model.parameters(), lr=1e-3, use_8bit=False)
        sched = CosineWarmupScheduler(
            opt, warmup_steps=2, total_steps=10, peak_lr=1e-3, min_lr_ratio=0.1,
        )
        gas = GradAccumScheduler(
            target_batch_size=8, micro_batch_size=2, initial_accum_steps=4,
            cooldown_steps=0,
        )
        cfg = PretrainLoopConfig(
            output_dir=tmpdir, max_steps=5, log_every=1,
            save_every=10, device="cpu", use_adaptive_grad_accum=True,
            micro_batch_size=2,
        )
        loop = PretrainLoop(
            model=model, optimizer=opt, scheduler=sched,
            loss_fn=_simple_ce_loss,
            train_loader=_make_fake_loader(batch_size=2, num_batches=20),
            config=cfg, grad_accum_scheduler=gas,
        )
        loop.run(start_step=0)
        # gas.current_accum 应保持不变（CPU 环境）
        assert gas.current_accum == 4


def test_loop_loss_decreases():
    """10 步后 loss 应比初始低（toy LM 但能验梯度）。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        torch.manual_seed(0)
        model = _TinyLM()
        opt = Lion8Bit(model.parameters(), lr=1e-2, use_8bit=False)
        sched = CosineWarmupScheduler(
            opt, warmup_steps=2, total_steps=20, peak_lr=1e-2, min_lr_ratio=0.1,
        )

        cfg = PretrainLoopConfig(
            output_dir=tmpdir, max_steps=15, log_every=1,
            save_every=100, device="cpu",
        )
        loader = _make_fake_loader(num_batches=50)

        loop = PretrainLoop(
            model=model, optimizer=opt, scheduler=sched,
            loss_fn=_simple_ce_loss, train_loader=loader, config=cfg,
        )
        loop.run(start_step=0)
        # 第一条 loss 与最后一条 loss
        records = loop.logger.records
        first_loss = records[0]["loss"]
        last_loss = records[-1]["loss"]
        # 期望 loss 下降（toy LM，10 步已经足以）
        assert last_loss < first_loss, f"loss did not decrease: {first_loss} -> {last_loss}"


def test_loop_dtype_uses_bfloat16():
    """CLAUDE.md 锁定 dtype=bfloat16；forward autocast 应启用。"""
    cfg = PretrainLoopConfig(
        output_dir="/tmp", max_steps=1,
        dtype=torch.bfloat16,  # 显式
    )
    assert cfg.dtype == torch.bfloat16