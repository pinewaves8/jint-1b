"""Day9 Step 3 —— selective_checkpoint 测试。"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from src.model.attention import GroupedQueryAttention
from src.model.block import TransformerBlock
from src.optim.selective_checkpoint import (
    CheckpointedBlock,
    SelectiveCheckpointConfig,
    apply_selective_checkpoint,
    apply_selective_checkpoint_to_blocks,
    estimate_checkpoint_memory_savings,
)


def _make_transformer_block():
    """带 checkpoint_enabled 的 TransformerBlock（Day10 原地置位方案）。"""
    attn = GroupedQueryAttention(
        hidden_dim=16, num_query_heads=2, num_kv_heads=1, head_dim=8,
        max_seq_len=64, native_ctx=64,
    )
    return TransformerBlock(attention=attn, hidden_dim=16, ffn_dim=24)


class _Block(nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.linear = nn.Linear(dim, dim)

    def forward(self, x):
        return self.linear(x)


# ---------- SelectiveCheckpointConfig 规则 ----------


def test_config_disabled_never_checkpoints():
    """enabled=False 时所有层都不 checkpoint。"""
    cfg = SelectiveCheckpointConfig(enabled=False, every_n=1, start_from=0)
    for i in range(100):
        assert not cfg.should_checkpoint(i)


def test_config_every_n_one_checkpoints_all_from_start():
    """every_n=1, start_from=0 → 所有层都 checkpoint。"""
    cfg = SelectiveCheckpointConfig(enabled=True, every_n=1, start_from=0)
    for i in range(10):
        assert cfg.should_checkpoint(i)


def test_config_every_n_two_checkpoints_alternating():
    """every_n=2 → start_from, start_from+2, start_from+4 ... checkpoint。"""
    cfg = SelectiveCheckpointConfig(enabled=True, every_n=2, start_from=0)
    expected = [True, False, True, False, True]
    for i, exp in enumerate(expected):
        assert cfg.should_checkpoint(i) == exp


def test_config_start_from_offsets():
    """start_from=N → N 之前的层都不 checkpoint。"""
    cfg = SelectiveCheckpointConfig(enabled=True, every_n=1, start_from=3)
    assert not cfg.should_checkpoint(0)
    assert not cfg.should_checkpoint(2)
    assert cfg.should_checkpoint(3)
    assert cfg.should_checkpoint(5)


def test_config_every_n_zero_disables():
    """every_n=0 是非法值，应该当作不 checkpoint。"""
    cfg = SelectiveCheckpointConfig(enabled=True, every_n=0, start_from=0)
    assert not cfg.should_checkpoint(0)


# ---------- CheckpointedBlock ----------


def test_checkpointed_block_eval_no_checkpoint():
    """eval 模式：block 正常 forward，不走 checkpoint。"""
    block = _Block()
    wrapped = CheckpointedBlock(block, enabled=True)

    # 训练模式：forward 走 checkpoint
    wrapped.train()
    x = torch.randn(2, 16, requires_grad=True)
    out = wrapped(x)
    assert out.shape == (2, 16)

    # eval 模式：直接 block forward
    wrapped.eval()
    block_out = block(x)
    out_eval = wrapped(x)
    assert torch.allclose(out_eval, block_out)


def test_checkpointed_block_disabled_acts_as_identity():
    """enabled=False 时就是 block forward。"""
    block = _Block()
    wrapped = CheckpointedBlock(block, enabled=False)
    wrapped.train()

    x = torch.randn(2, 16)
    block_out = block(x)
    wrapped_out = wrapped(x)
    assert torch.allclose(block_out, wrapped_out)


def test_checkpointed_block_gradients_flow():
    """checkpoint 后梯度仍能正确反传。"""
    block = _Block()
    wrapped = CheckpointedBlock(block, enabled=True)
    wrapped.train()

    x = torch.randn(2, 16, requires_grad=True)
    out = wrapped(x).sum()
    out.backward()
    # block.linear.weight 应有 grad
    assert block.linear.weight.grad is not None
    assert block.linear.weight.grad.abs().sum() > 0


# ---------- apply_selective_checkpoint ----------


def test_apply_wraps_only_selected_layers():
    """只 wrap 选中的层。"""
    blocks = nn.ModuleList([_Block() for _ in range(4)])
    config = SelectiveCheckpointConfig(enabled=True, every_n=2, start_from=0)
    new_blocks = apply_selective_checkpoint(blocks, config)

    assert len(new_blocks) == 4
    assert isinstance(new_blocks[0], CheckpointedBlock)  # 0: True
    assert not isinstance(new_blocks[1], CheckpointedBlock)  # 1: False
    assert isinstance(new_blocks[2], CheckpointedBlock)  # 2: True
    assert not isinstance(new_blocks[3], CheckpointedBlock)  # 3: False


def test_apply_disabled_preserves_original():
    """enabled=False 时不 wrap。"""
    blocks = nn.ModuleList([_Block() for _ in range(3)])
    config = SelectiveCheckpointConfig(enabled=False)
    new_blocks = apply_selective_checkpoint(blocks, config)

    for b in new_blocks:
        assert not isinstance(b, CheckpointedBlock)


# ---------- apply_selective_checkpoint_to_blocks（Day10 原地置位）----------


def test_apply_to_blocks_sets_flags():
    """原地置位：selected 层 checkpoint_enabled=True，其余 False。"""
    blocks = nn.ModuleList([_make_transformer_block() for _ in range(4)])
    config = SelectiveCheckpointConfig(enabled=True, every_n=2, start_from=0)
    n = apply_selective_checkpoint_to_blocks(blocks, config)

    assert n == 2
    assert [b.checkpoint_enabled for b in blocks] == [True, False, True, False]


def test_apply_to_blocks_param_paths_unchanged():
    """关键：不改变参数注册路径 → state_dict key 与未启用时完全一致（resume 兼容）。"""
    def make_model():
        from src.model.transformer import Base1BConfig, Transformer1B
        cfg = Base1BConfig(
            hidden_dim=32, num_layers=2, num_query_heads=4, num_kv_heads=2,
            head_dim=8, ffn_dim=48, vocab_size=100,
            native_context=64, rope_extrapolation_max=128,
            swa_layer_buckets=[(0, 2, None)],
        )
        return Transformer1B(cfg)

    m1 = make_model()
    keys_plain = set(m1.state_dict().keys())

    m2 = make_model()
    apply_selective_checkpoint_to_blocks(
        m2.blocks, SelectiveCheckpointConfig(enabled=True, every_n=1)
    )
    keys_ckpt = set(m2.state_dict().keys())

    assert keys_plain == keys_ckpt, (
        f"param paths changed under checkpoint: "
        f"only-in-plain={keys_plain - keys_ckpt}, only-in-ckpt={keys_ckpt - keys_plain}"
    )


def test_apply_to_blocks_start_from():
    """start_from 控制置位范围。"""
    blocks = nn.ModuleList([_make_transformer_block() for _ in range(4)])
    config = SelectiveCheckpointConfig(enabled=True, every_n=1, start_from=2)
    n = apply_selective_checkpoint_to_blocks(blocks, config)

    assert n == 2
    assert [b.checkpoint_enabled for b in blocks] == [False, False, True, True]


def test_apply_to_blocks_disabled_sets_none():
    """enabled=False → 全部 False，返回 0。"""
    blocks = nn.ModuleList([_make_transformer_block() for _ in range(3)])
    n = apply_selective_checkpoint_to_blocks(
        blocks, SelectiveCheckpointConfig(enabled=False)
    )
    assert n == 0
    assert all(b.checkpoint_enabled is False for b in blocks)


def test_apply_to_blocks_unsupported_layer_raises():
    """需要 checkpoint 的层不支持 checkpoint_enabled → 报错（而非静默跳过）。"""
    blocks = nn.ModuleList([_Block(), _make_transformer_block()])
    with pytest.raises(ValueError, match="checkpoint_enabled"):
        apply_selective_checkpoint_to_blocks(
            blocks, SelectiveCheckpointConfig(enabled=True, every_n=1)
        )


# ---------- estimate_checkpoint_memory_savings ----------


def test_estimate_disabled_is_zero():
    """disabled 时节省 0%。"""
    config = SelectiveCheckpointConfig(enabled=False)
    info = estimate_checkpoint_memory_savings(num_layers=26, config=config)
    assert info["ratio"] == 0.0
    assert info["est_mem_savings_pct"] == 0.0
    assert info["est_speed_overhead_pct"] == 0.0


def test_estimate_all_checkpoints():
    """全部 checkpoint → 80% 显存节省 / 30% 速度开销。"""
    config = SelectiveCheckpointConfig(enabled=True, every_n=1, start_from=0)
    info = estimate_checkpoint_memory_savings(num_layers=26, config=config)
    assert info["checkpointed_layers"] == 26
    assert info["ratio"] == 1.0
    assert info["est_mem_savings_pct"] == pytest.approx(80.0)
    assert info["est_speed_overhead_pct"] == pytest.approx(30.0)


def test_estimate_half_checkpoints():
    """一半 checkpoint → 40% 显存 / 15% 时间。"""
    config = SelectiveCheckpointConfig(enabled=True, every_n=2, start_from=0)
    info = estimate_checkpoint_memory_savings(num_layers=26, config=config)
    assert info["checkpointed_layers"] == 13
    assert info["ratio"] == pytest.approx(0.5)
    assert info["est_mem_savings_pct"] == pytest.approx(40.0)


def test_estimate_with_offset():
    """start_from 限制 checkpoint 范围。"""
    config = SelectiveCheckpointConfig(enabled=True, every_n=1, start_from=20)
    info = estimate_checkpoint_memory_savings(num_layers=26, config=config)
    assert info["checkpointed_layers"] == 6
    assert info["ratio"] == pytest.approx(6 / 26)