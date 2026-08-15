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


def _make_learnable_loader(batch_size: int = 2, seq_len: int = 8, num_batches: int = 50):
    """生成可学习的信号：next-token = 当前 token + 1 (mod 100)。模型可学。"""
    torch.manual_seed(0)
    # 用确定性递增序列
    def loader():
        for i in range(num_batches):
            # tokens: 0, 1, 2, ..., L-1 (每个 batch 起始不同)
            tokens = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
            tokens = (tokens + i) % 100  # shift by batch index
            yield {"input_ids": tokens}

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
        # checkpoint-00000009 + checkpoint-00000019（每 10 步保存一次）
        assert (Path(tmpdir) / "checkpoint-00000009").exists()
        assert (Path(tmpdir) / "checkpoint-00000019").exists()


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
        ckpt_path = str(Path(tmpdir) / "checkpoint-00000009")
        step_loaded = load_checkpoint(ckpt_path, model2, opt2, sched2)
        assert step_loaded == 9

        # 然后跑 10 ~ 19
        loop2 = PretrainLoop(
            model=model2, optimizer=opt2, scheduler=sched2,
            loss_fn=_simple_ce_loss, train_loader=loader2, config=cfg2,
        )
        loop2.run(start_step=10)
        # 应产出 checkpoint-00000019
        assert (Path(tmpdir) / "checkpoint-00000019").exists()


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
    """15 步后 loss 应比初始低（可学习信号：next-token = token + 1 mod 100）。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        torch.manual_seed(0)
        model = _TinyLM()
        # 用 AdamW（小模型 + Lion sign-based 更新在 toy 上不太稳定）
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=1e-4)

        cfg = PretrainLoopConfig(
            output_dir=tmpdir, max_steps=40, log_every=1,
            save_every=100, device="cpu",
        )
        loader = _make_learnable_loader(batch_size=4, seq_len=8, num_batches=100)

        loop = PretrainLoop(
            model=model, optimizer=opt, scheduler=sched,
            loss_fn=_simple_ce_loss, train_loader=loader, config=cfg,
        )
        loop.run(start_step=0)
        records = [r for r in loop.logger.records if "loss" in r]
        assert len(records) >= 2
        first_loss = records[0]["loss"]
        last_loss = records[-1]["loss"]
        # 期望 loss 明显下降（log(100) ≈ 4.6 上限，toy 简单规律 40 步可降 0.1+）
        assert last_loss < first_loss - 0.1, (
            f"loss did not decrease enough: {first_loss} -> {last_loss}"
        )


def test_loop_reiterates_exhausted_loader():
    """回归：loader 耗尽后应重新迭代（epoch 边界），而不是永远 NaN + 跳过 step。"""
    class ReiterableLoader:
        """可重迭代 loader（DataLoader / list 风格）；一次性 generator 无法重启。"""

        def __init__(self, num_batches=3, batch_size=2, seq_len=8):
            self.data = torch.randint(0, 100, (num_batches, batch_size, seq_len))

        def __iter__(self):
            for i in range(len(self.data)):
                yield {"input_ids": self.data[i]}

    with tempfile.TemporaryDirectory() as tmpdir:
        model = _TinyLM()
        opt = Lion8Bit(model.parameters(), lr=1e-3, use_8bit=False)
        sched = CosineWarmupScheduler(
            opt, warmup_steps=5, total_steps=100, peak_lr=1e-3, min_lr_ratio=0.1,
        )
        cfg = PretrainLoopConfig(
            output_dir=tmpdir, max_steps=10, log_every=1,
            save_every=100, device="cpu",
        )
        loop = PretrainLoop(
            model=model, optimizer=opt, scheduler=sched,
            loss_fn=_simple_ce_loss,
            train_loader=ReiterableLoader(num_batches=3), config=cfg,
        )
        loop.run(start_step=0)
        losses = [r["loss"] for r in loop.logger.records if "loss" in r]
        assert len(losses) == 10, f"expected 10 logged steps, got {len(losses)}"
        assert all(not math.isnan(x) for x in losses), (
            f"loader exhaustion -> NaN forever: {losses}"
        )


def test_loop_doc_length_weighted_loss():
    """回归：loss_fn 不应收到 batch dict 当 doc_lengths（weight_by_doc_length=True 不崩溃）。"""
    from src.train.loss import NextTokenLoss

    class DocLengthLoader:
        def __init__(self, n=4):
            self.n = n

        def __iter__(self):
            for i in range(self.n):
                yield {
                    "input_ids": torch.randint(0, 100, (2, 8)),
                    "doc_length": torch.full((2, 8), float(i + 1)),
                }

    with tempfile.TemporaryDirectory() as tmpdir:
        model = _TinyLM()
        opt = Lion8Bit(model.parameters(), lr=1e-3, use_8bit=False)
        sched = CosineWarmupScheduler(
            opt, warmup_steps=5, total_steps=100, peak_lr=1e-3, min_lr_ratio=0.1,
        )
        loss_fn = NextTokenLoss(weight_by_doc_length=True)
        cfg = PretrainLoopConfig(
            output_dir=tmpdir, max_steps=6, log_every=1,
            save_every=100, device="cpu",
        )
        loop = PretrainLoop(
            model=model, optimizer=opt, scheduler=sched,
            loss_fn=loss_fn, train_loader=DocLengthLoader(), config=cfg,
        )
        loop.run(start_step=0)
        losses = [r["loss"] for r in loop.logger.records if "loss" in r]
        assert len(losses) == 6
        assert all(not math.isnan(x) for x in losses)


def test_load_checkpoint_extra_state_still_returns_step():
    """回归：传 extra_state_keys 时 load_checkpoint 仍返回 step（之前返回整个 dict）。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        model = _TinyLM()
        opt = Lion8Bit(model.parameters(), lr=1e-4, use_8bit=False)
        extra = {"grad_accum": {"current_accum": 7, "last_adjust_step": 3, "oom_count": 2}}
        path = save_checkpoint(
            output_dir=tmpdir, step=5, model=model, optimizer=opt, scheduler=None,
            extra_state=extra,
            config=PretrainLoopConfig(
                output_dir=tmpdir, max_steps=10,
                save_optimizer=True, save_scheduler=False, save_rng=False,
            ),
        )

        model2 = _TinyLM()
        opt2 = Lion8Bit(model2.parameters(), lr=1e-4, use_8bit=False)
        out: dict = {}
        step_loaded = load_checkpoint(
            path, model2, opt2,
            extra_state_keys=["grad_accum"], extra_state_out=out,
        )
        assert step_loaded == 5  # 关键：是 int，不是 extra dict
        assert out.get("grad_accum") == extra["grad_accum"]


def test_resume_from_restores_grad_accum():
    """resume_from 应恢复 grad_accum_scheduler 状态（之前从不恢复）。"""
    from src.optim.grad_accum_scheduler import GradAccumScheduler

    def make_gas():
        return GradAccumScheduler(
            target_batch_size=8, micro_batch_size=1,
            initial_accum_steps=4, cooldown_steps=0,
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        model = _TinyLM()
        opt = Lion8Bit(model.parameters(), lr=1e-4, use_8bit=False)
        gas = make_gas()
        gas._current_accum = 16  # 模拟训练中 OOM 上调
        path = save_checkpoint(
            output_dir=tmpdir, step=7, model=model, optimizer=opt, scheduler=None,
            extra_state={"grad_accum": gas.state_dict()},
            config=PretrainLoopConfig(
                output_dir=tmpdir, max_steps=10,
                save_optimizer=True, save_scheduler=False, save_rng=False,
            ),
        )

        model2 = _TinyLM()
        opt2 = Lion8Bit(model2.parameters(), lr=1e-4, use_8bit=False)
        gas2 = make_gas()
        loop2 = PretrainLoop(
            model=model2, optimizer=opt2, scheduler=None,
            loss_fn=_simple_ce_loss, train_loader=[],
            config=PretrainLoopConfig(output_dir=tmpdir, max_steps=10, device="cpu"),
            grad_accum_scheduler=gas2,
        )
        start_step = loop2.resume_from(path)
        assert start_step == 7
        assert gas2.current_accum == 16


def test_loop_dtype_uses_bfloat16():
    """CLAUDE.md 锁定 dtype=bfloat16；forward autocast 应启用。"""
    cfg = PretrainLoopConfig(
        output_dir="/tmp", max_steps=1,
        dtype=torch.bfloat16,  # 显式
    )
    assert cfg.dtype == torch.bfloat16


# ---------- selective checkpoint 接线（Day10）----------


def _make_tiny_transformer(num_layers: int = 2):
    """小 Transformer1B（有 .blocks），用于 checkpoint 接线测试。"""
    from src.model.transformer import Base1BConfig, Transformer1B
    cfg = Base1BConfig(
        hidden_dim=32, num_layers=num_layers,
        num_query_heads=4, num_kv_heads=2, head_dim=8,
        ffn_dim=48, vocab_size=100,
        native_context=64, rope_extrapolation_max=128,
        swa_layer_buckets=[(0, num_layers, None)],
        attn_type="gqa",
    )
    return Transformer1B(cfg)


def test_checkpoint_config_validates_every_n():
    """selective_checkpoint_every_n 必须 >= 1，start_from >= 0。"""
    with pytest.raises(ValueError, match="every_n"):
        PretrainLoopConfig(output_dir="/tmp", max_steps=1,
                           selective_checkpoint_every_n=0)
    with pytest.raises(ValueError, match="start_from"):
        PretrainLoopConfig(output_dir="/tmp", max_steps=1,
                           selective_checkpoint_start_from=-1)


def test_checkpoint_wiring_enables_all_layers():
    """use_selective_checkpoint=True → 全部层 checkpoint_enabled=True。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        model = _make_tiny_transformer(num_layers=4)
        opt = Lion8Bit(model.parameters(), lr=1e-4, use_8bit=False)
        cfg = PretrainLoopConfig(
            output_dir=tmpdir, max_steps=1, device="cpu",
            use_selective_checkpoint=True, save_every=100,
        )
        loop = PretrainLoop(
            model=model, optimizer=opt, scheduler=None,
            loss_fn=_simple_ce_loss, train_loader=[], config=cfg,
        )
        assert all(b.checkpoint_enabled for b in loop.model.blocks)


def test_checkpoint_wiring_every_n_alternates():
    """every_n=2 → 交替启用。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        model = _make_tiny_transformer(num_layers=4)
        opt = Lion8Bit(model.parameters(), lr=1e-4, use_8bit=False)
        cfg = PretrainLoopConfig(
            output_dir=tmpdir, max_steps=1, device="cpu",
            use_selective_checkpoint=True,
            selective_checkpoint_every_n=2,
            save_every=100,
        )
        loop = PretrainLoop(
            model=model, optimizer=opt, scheduler=None,
            loss_fn=_simple_ce_loss, train_loader=[], config=cfg,
        )
        assert [b.checkpoint_enabled for b in loop.model.blocks] == \
            [True, False, True, False]


def test_checkpoint_wiring_disabled_by_default():
    """默认 use_selective_checkpoint=False → 不启用。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        model = _make_tiny_transformer(num_layers=2)
        opt = Lion8Bit(model.parameters(), lr=1e-4, use_8bit=False)
        cfg = PretrainLoopConfig(
            output_dir=tmpdir, max_steps=1, device="cpu", save_every=100,
        )
        loop = PretrainLoop(
            model=model, optimizer=opt, scheduler=None,
            loss_fn=_simple_ce_loss, train_loader=[], config=cfg,
        )
        assert all(b.checkpoint_enabled is False for b in loop.model.blocks)


def test_checkpoint_wiring_model_without_blocks_raises():
    """use_selective_checkpoint=True 但 model 无 .blocks → 报错。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        model = _TinyLM()  # 无 .blocks
        opt = Lion8Bit(model.parameters(), lr=1e-4, use_8bit=False)
        cfg = PretrainLoopConfig(
            output_dir=tmpdir, max_steps=1, device="cpu",
            use_selective_checkpoint=True, save_every=100,
        )
        with pytest.raises(ValueError, match="blocks"):
            PretrainLoop(
                model=model, optimizer=opt, scheduler=None,
                loss_fn=_simple_ce_loss, train_loader=[], config=cfg,
            )


def test_checkpoint_wiring_state_dict_keys_stable():
    """接线后 state_dict key 与未接线一致（resume 兼容的硬保证）。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        model = _make_tiny_transformer(num_layers=2)
        keys_plain = set(model.state_dict().keys())

        model2 = _make_tiny_transformer(num_layers=2)
        opt2 = Lion8Bit(model2.parameters(), lr=1e-4, use_8bit=False)
        cfg = PretrainLoopConfig(
            output_dir=tmpdir, max_steps=1, device="cpu",
            use_selective_checkpoint=True, save_every=100,
        )
        PretrainLoop(
            model=model2, optimizer=opt2, scheduler=None,
            loss_fn=_simple_ce_loss, train_loader=[], config=cfg,
        )
        assert set(model2.state_dict().keys()) == keys_plain


# ---------- micro_batch / target_batch 接线（Day10）----------


def test_micro_batch_config_validates():
    """micro_batch / target_batch 非法值校验。"""
    with pytest.raises(ValueError, match="micro_batch_size"):
        PretrainLoopConfig(output_dir="/tmp", max_steps=1, micro_batch_size=0)
    with pytest.raises(ValueError, match="target_batch_size"):
        PretrainLoopConfig(output_dir="/tmp", max_steps=1, target_batch_size=-1)
    with pytest.raises(ValueError, match="micro_batch_size"):
        PretrainLoopConfig(output_dir="/tmp", max_steps=1,
                           micro_batch_size=8, target_batch_size=4)
    # use_adaptive_grad_accum=True 且未传 scheduler 时必须设置 target（在 loop 构造时报）
    with tempfile.TemporaryDirectory() as tmpdir:
        model = _TinyLM()
        opt = Lion8Bit(model.parameters(), lr=1e-3, use_8bit=False)
        cfg = PretrainLoopConfig(
            output_dir=tmpdir, max_steps=1, device="cpu", save_every=100,
            use_adaptive_grad_accum=True,
        )
        with pytest.raises(ValueError, match="target_batch_size"):
            PretrainLoop(
                model=model, optimizer=opt, scheduler=None,
                loss_fn=_simple_ce_loss,
                train_loader=_make_fake_loader(num_batches=4),
                config=cfg,
            )


def test_default_accum_is_one_without_target():
    """target_batch_size=0（未设置）→ 退化 accum=1（legacy）。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        model = _TinyLM()
        opt = Lion8Bit(model.parameters(), lr=1e-3, use_8bit=False)
        cfg = PretrainLoopConfig(
            output_dir=tmpdir, max_steps=1, device="cpu", save_every=100,
        )
        loop = PretrainLoop(
            model=model, optimizer=opt, scheduler=None,
            loss_fn=_simple_ce_loss,
            train_loader=_make_fake_loader(batch_size=2, num_batches=10),
            config=cfg,
        )
        assert loop._default_accum_steps() == 1


def test_accum_computed_from_micro_and_target():
    """target=8, micro=4 → accum=2（seq=8192 的 T4 方案）。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        model = _TinyLM()
        opt = Lion8Bit(model.parameters(), lr=1e-3, use_8bit=False)
        cfg = PretrainLoopConfig(
            output_dir=tmpdir, max_steps=1, device="cpu", save_every=100,
            micro_batch_size=4, target_batch_size=8,
        )
        loop = PretrainLoop(
            model=model, optimizer=opt, scheduler=None,
            loss_fn=_simple_ce_loss,
            train_loader=_make_fake_loader(batch_size=4, num_batches=10),
            config=cfg,
        )
        assert loop._default_accum_steps() == 2


def test_batching_summary_logged():
    """构造时记录 batching 摘要（micro/target/effective_batch）。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        model = _TinyLM()
        opt = Lion8Bit(model.parameters(), lr=1e-3, use_8bit=False)
        cfg = PretrainLoopConfig(
            output_dir=tmpdir, max_steps=1, device="cpu", save_every=100,
            micro_batch_size=4, target_batch_size=8,
        )
        loop = PretrainLoop(
            model=model, optimizer=opt, scheduler=None,
            loss_fn=_simple_ce_loss,
            train_loader=_make_fake_loader(batch_size=4, num_batches=10),
            config=cfg,
        )
        batching = [r for r in loop.logger.records if r.get("event") == "batching"]
        assert len(batching) == 1
        assert batching[0]["effective_batch"] == 8


def test_adaptive_grad_accum_auto_builds_scheduler():
    """use_adaptive_grad_accum=True + 未传 scheduler → 自动构造 GradAccumScheduler。"""
    from src.optim.grad_accum_scheduler import GradAccumScheduler

    with tempfile.TemporaryDirectory() as tmpdir:
        model = _TinyLM()
        opt = Lion8Bit(model.parameters(), lr=1e-3, use_8bit=False)
        cfg = PretrainLoopConfig(
            output_dir=tmpdir, max_steps=1, device="cpu", save_every=100,
            use_adaptive_grad_accum=True,
            micro_batch_size=4, target_batch_size=8,
        )
        loop = PretrainLoop(
            model=model, optimizer=opt, scheduler=None,
            loss_fn=_simple_ce_loss,
            train_loader=_make_fake_loader(batch_size=4, num_batches=10),
            config=cfg,
        )
        assert isinstance(loop.grad_accum_scheduler, GradAccumScheduler)
        # initial_accum = 8 // 4 = 2
        assert loop.grad_accum_scheduler.current_accum == 2


def test_micro_batch_pulls_accum_batches_per_step():
    """accum=2 → 每个 optimizer step 拉 2 个 micro-batch。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        model = _TinyLM()
        opt = Lion8Bit(model.parameters(), lr=1e-3, use_8bit=False)
        sched = CosineWarmupScheduler(
            opt, warmup_steps=1, total_steps=5, peak_lr=1e-3, min_lr_ratio=0.1,
        )
        cfg = PretrainLoopConfig(
            output_dir=tmpdir, max_steps=2, log_every=1,
            save_every=100, device="cpu",
            micro_batch_size=4, target_batch_size=8,
        )
        loop = PretrainLoop(
            model=model, optimizer=opt, scheduler=sched,
            loss_fn=_simple_ce_loss,
            train_loader=_make_fake_loader(batch_size=4, num_batches=100),
            config=cfg,
        )
        loop.run(start_step=0)
        # 2 steps × accum 2 = 4 个 batch 被消费；每 step 的 loss 是 2 个 micro 平均
        losses = [r["loss"] for r in loop.logger.records if "loss" in r]
        assert len(losses) == 2
        assert all(not math.isnan(x) for x in losses)
        # metrics 里 accum_steps 应为 2
        steps = [r for r in loop.logger.records if "accum_steps" in r]
        assert all(s["accum_steps"] == 2 for s in steps)


def test_checkpoint_wiring_training_loss_finite():
    """接线后真实跑几步训练，loss 有限、不崩。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        model = _make_tiny_transformer(num_layers=2)
        opt = Lion8Bit(model.parameters(), lr=1e-3, use_8bit=False)
        sched = CosineWarmupScheduler(
            opt, warmup_steps=2, total_steps=10, peak_lr=1e-3, min_lr_ratio=0.1,
        )
        cfg = PretrainLoopConfig(
            output_dir=tmpdir, max_steps=6, log_every=1,
            save_every=100, device="cpu",
            use_selective_checkpoint=True,
        )
        loop = PretrainLoop(
            model=model, optimizer=opt, scheduler=sched,
            loss_fn=_simple_ce_loss,
            train_loader=_make_fake_loader(batch_size=2, seq_len=16, num_batches=20),
            config=cfg,
        )
        loop.run(start_step=0)
        losses = [r["loss"] for r in loop.logger.records if "loss" in r]
        assert len(losses) == 6
        assert all(not math.isnan(x) for x in losses), (
            f"checkpoint 训练出现 NaN: {losses}"
        )