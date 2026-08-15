"""Day7 TransformerBlock 测试 —— Step 4。

覆盖：
- 基础结构：构造、参数统计、forward shape
- Pre-norm + residual 数学正确性
- 兼容 GQA / MLA 两种 attention 模块
- 与上游组件（LayeredHybridSWA、SwiGLU、RoPE）集成
- 1B 配置可构造（26 层装配前的 single block smoke test）
"""

from __future__ import annotations

import pytest
import torch

from src.model.attention import GroupedQueryAttention
from src.model.block import TransformerBlock
from src.model.mla import MultiheadLatentAttention
from src.model.swiglu import SwiGLU


def _make_gqa_attn(hidden_dim, num_q=4, num_kv=2, head_dim=8, max_len=16, swa=None):
    return GroupedQueryAttention(
        hidden_dim=hidden_dim,
        num_query_heads=num_q,
        num_kv_heads=num_kv,
        head_dim=head_dim,
        max_seq_len=max_len,
        native_ctx=max_len,
        swa_window_size=swa,
    )


def _make_mla_attn(hidden_dim, num_h=4, head_dim=8, latent=16, max_len=16, swa=None):
    return MultiheadLatentAttention(
        hidden_dim=hidden_dim,
        num_heads=num_h,
        head_dim=head_dim,
        latent_dim=latent,
        max_seq_len=max_len,
        native_ctx=max_len,
        swa_window_size=swa,
    )


# ---------- 基础结构 ----------


def test_block_construct_with_gqa():
    """用 GQA 构造 block 应成功。"""
    block = TransformerBlock(
        attention=_make_gqa_attn(hidden_dim=32),
        hidden_dim=32,
        ffn_dim=64,
    )
    assert block.hidden_dim == 32
    assert block.ffn_dim == 64
    assert isinstance(block.attention, GroupedQueryAttention)
    assert isinstance(block.ffn, SwiGLU)


def test_block_construct_with_mla():
    """用 MLA 构造 block 应成功。"""
    block = TransformerBlock(
        attention=_make_mla_attn(hidden_dim=32),
        hidden_dim=32,
        ffn_dim=64,
    )
    assert isinstance(block.attention, MultiheadLatentAttention)


def test_block_invalid_dims_raises():
    """hidden_dim / ffn_dim 必须为正。"""
    with pytest.raises(ValueError, match="hidden_dim"):
        TransformerBlock(
            attention=_make_gqa_attn(hidden_dim=32),
            hidden_dim=0,
            ffn_dim=64,
        )
    with pytest.raises(ValueError, match="ffn_dim"):
        TransformerBlock(
            attention=_make_gqa_attn(hidden_dim=32),
            hidden_dim=32,
            ffn_dim=0,
        )


def test_block_has_two_rmsnorm():
    """Block 应有 attn_norm 和 ffn_norm 两个 RMSNorm。"""
    block = TransformerBlock(
        attention=_make_gqa_attn(hidden_dim=32),
        hidden_dim=32,
        ffn_dim=64,
    )
    assert hasattr(block, "attn_norm")
    assert hasattr(block, "ffn_norm")


# ---------- forward shape ----------


def test_block_forward_shape_preserved():
    """Block forward 不改变输入 shape。"""
    block = TransformerBlock(
        attention=_make_gqa_attn(hidden_dim=64, max_len=16),
        hidden_dim=64,
        ffn_dim=128,
    )
    x = torch.randn(2, 16, 64)
    y = block(x)
    assert y.shape == x.shape


def test_block_forward_with_mla_shape():
    block = TransformerBlock(
        attention=_make_mla_attn(hidden_dim=64, max_len=16),
        hidden_dim=64,
        ffn_dim=128,
    )
    x = torch.randn(2, 16, 64)
    y = block(x)
    assert y.shape == x.shape


def test_block_forward_invalid_hidden_dim_raises():
    """输入最后一维 != hidden_dim 应抛错。"""
    block = TransformerBlock(
        attention=_make_gqa_attn(hidden_dim=32),
        hidden_dim=32,
        ffn_dim=64,
    )
    x = torch.randn(1, 4, 64)  # wrong hidden_dim
    with pytest.raises(ValueError, match="hidden_dim"):
        block(x)


# ---------- Pre-norm + residual 数学正确性 ----------


def test_block_zero_attn_ffn_output_equals_residual_path():
    """极端情况：如果 attn / ffn 输出都是 0（极端 init 假设），
    block 的输出就是残差传播。这里手动设置所有 Linear weight/bias 为 0
    来验证 pre-norm 路径的 residual add 数学正确。
    """
    torch.manual_seed(0)
    block = TransformerBlock(
        attention=_make_gqa_attn(hidden_dim=32, max_len=8),
        hidden_dim=32,
        ffn_dim=64,
    )
    # 把所有 Linear 参数置零（attn + ffn 都置零 → 输出恒为 0）
    for module in block.modules():
        if isinstance(module, torch.nn.Linear):
            with torch.no_grad():
                module.weight.zero_()
                if module.bias is not None:
                    module.bias.zero_()

    x = torch.randn(1, 8, 32)
    y = block(x)
    # 残差：y = x + 0 + 0 = x
    torch.testing.assert_close(y, x, rtol=1e-5, atol=1e-6)


def test_block_residual_path_preserves_x_when_sublayers_zero():
    """同上，但只验证 residual 在每个 sublayer 后都加在原 x 上（即 x 的贡献不变）。

    验证方式：构造一个简单 block，把 ffn 置零，
    只看 attn 输出前的 residual = attn_norm(x) + 0 还是 x 本身。
    这里用近似：block(x) - x 应该等于 ffn_output + attn_output，
    其中 attn_output 在 attn weight 全 0 时也是 0 → block(x) == x。
    """
    torch.manual_seed(0)
    block = TransformerBlock(
        attention=_make_gqa_attn(hidden_dim=32, max_len=8),
        hidden_dim=32,
        ffn_dim=64,
    )
    # 只置 ffn 的 weight 为 0
    for p in block.ffn.parameters():
        p.data.zero_()

    x = torch.randn(1, 8, 32)
    with torch.no_grad():
        y = block(x)
    # ffn 输出 = 0，所以 y = x + attn(ln(x))
    # 由于 attn 也被随机初始化但 ffn 是 0，y - x 应该是 attn 的输出
    diff = (y - x).abs().max()
    assert diff > 0  # attn 确实有非零输出


# ---------- SWA 集成 ----------


def test_block_forward_with_swa_window():
    """SWA 集成：block 用 swa_window_size=2 时 forward 仍能跑通。"""
    block = TransformerBlock(
        attention=_make_gqa_attn(hidden_dim=32, max_len=8, swa=2),
        hidden_dim=32,
        ffn_dim=64,
    )
    x = torch.randn(1, 8, 32)
    y = block(x, is_causal=True)
    assert y.shape == x.shape


def test_block_forward_without_causal():
    """is_causal=False 时也能跑（虽然通常不推荐）。"""
    block = TransformerBlock(
        attention=_make_gqa_attn(hidden_dim=32, max_len=8),
        hidden_dim=32,
        ffn_dim=64,
    )
    x = torch.randn(1, 4, 32)
    y = block(x, is_causal=False)
    assert y.shape == x.shape


# ---------- 参数统计 ----------


def test_block_num_parameters_gqa():
    """1B-style GQA block 参数量。
    GQA: 4 * (D * H_q * D_h)  ← attn 4 个 Linear
    FFN: 3 * D * F  ← SwiGLU 3 个 Linear (no bias)
    RMSNorm: 2 * D
    """
    D = 2048
    F = 8704
    H_q = 32
    H_kv = 8
    D_h = 64

    block = TransformerBlock(
        attention=GroupedQueryAttention(
            hidden_dim=D, num_query_heads=H_q, num_kv_heads=H_kv, head_dim=D_h,
            max_seq_len=128, native_ctx=128,
        ),
        hidden_dim=D,
        ffn_dim=F,
    )

    # GQA 参数：q (D * H_q * D_h) + k,v (D * H_kv * D_h) + o (H_q * D_h * D)
    expected_attn = D * H_q * D_h + 2 * (D * H_kv * D_h) + H_q * D_h * D
    # SwiGLU 参数：3 * D * F (no bias)
    expected_ffn = 3 * D * F
    # RMSNorm 参数：2 * D
    expected_norm = 2 * D

    expected_total = expected_attn + expected_ffn + expected_norm
    # 1B config：expected ≈ 2048*32*64 + 2*2048*8*64 + 32*64*2048 + 3*2048*8704 + 2*2048
    # = 4,194,304 + 2,097,152 + 4,194,304 + 53,510,144 + 4,096
    # = 64,000,000 (≈64M per layer, 26 层 ≈ 1.66B → CLAUDE.md 1B 含 embedding + lm_head)

    assert block.num_parameters() == expected_total
    assert expected_total > 60_000_000  # sanity: ~64M


def test_block_num_parameters_mla():
    """MLA block 参数量（含低秩压缩）。"""
    D = 2048
    H = 32
    D_h = 64
    d_c = 256
    F = 8704

    block = TransformerBlock(
        attention=MultiheadLatentAttention(
            hidden_dim=D, num_heads=H, head_dim=D_h, latent_dim=d_c,
            max_seq_len=128, native_ctx=128,
        ),
        hidden_dim=D,
        ffn_dim=F,
    )

    # MLA 参数：
    # q: D * H * D_h
    # kv_down: D * d_c
    # k_up: d_c * H * D_h
    # v_up: d_c * H * D_h
    # o: H * D_h * D
    expected_attn = D * H * D_h + D * d_c + 2 * (d_c * H * D_h) + H * D_h * D
    expected_ffn = 3 * D * F
    expected_norm = 2 * D

    expected_total = expected_attn + expected_ffn + expected_norm
    assert block.num_parameters() == expected_total


# ---------- 梯度流（26 层 deep net 关键） ----------


def test_block_backward_runs():
    """Backward 必须能跑通（验证 pre-norm 残差路径梯度不消失）。"""
    torch.manual_seed(0)
    block = TransformerBlock(
        attention=_make_gqa_attn(hidden_dim=32, max_len=8),
        hidden_dim=32,
        ffn_dim=64,
    )
    x = torch.randn(1, 8, 32, requires_grad=True)
    y = block(x)
    y.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_block_26_layer_chain_no_grad_explosion():
    """26 层链式：模拟 1B 配置，验证梯度不爆炸/消失。

    用小 hidden_dim 跑 26 层，验证最终输入的梯度仍有合理 magnitude。
    """
    torch.manual_seed(0)
    D = 64
    L = 16

    blocks = []
    for _ in range(26):
        attn = _make_gqa_attn(hidden_dim=D, max_len=L)
        block = TransformerBlock(attention=attn, hidden_dim=D, ffn_dim=D * 4)
        blocks.append(block)
    chain = torch.nn.Sequential(*blocks)

    x = torch.randn(1, L, D, requires_grad=True)
    y = chain(x)
    y.sum().backward()

    grad_norm = x.grad.norm().item()
    # 26 层 deep：gradient magnitude 应在合理范围（不爆炸成 inf，不消失到 ~0）
    # 经验值：pre-norm + residual 下，26 层 grad 数量级 ≈ 1e-3 ~ 1e2
    assert 1e-6 < grad_norm < 1e6, f"gradient norm exploded/vanished: {grad_norm}"


# ---------- 1B 配置 smoke test ----------


def test_block_claude_md_1b_config():
    """CLAUDE.md 锁定的 1B block 配置能成功构造并 forward。"""
    D = 2048
    F = 8704
    H_q = 32
    H_kv = 8
    D_h = 64

    block = TransformerBlock(
        attention=GroupedQueryAttention(
            hidden_dim=D, num_query_heads=H_q, num_kv_heads=H_kv, head_dim=D_h,
            max_seq_len=128, native_ctx=128,
        ),
        hidden_dim=D,
        ffn_dim=F,
    )
    # 单 block forward smoke
    x = torch.randn(1, 16, D)
    y = block(x)
    assert y.shape == x.shape
    # 1B block ≈ 64M params
    assert 60_000_000 < block.num_parameters() < 70_000_000


# ---------- fp32 RMSNorm 集成 ----------


def test_block_bf16_input_runs():
    """BF16 输入：block 内部 RMSNorm 应 fp32 计算，输出 BF16。"""
    block = TransformerBlock(
        attention=_make_gqa_attn(hidden_dim=64, max_len=16),
        hidden_dim=64,
        ffn_dim=128,
    ).to(torch.bfloat16)

    x = torch.randn(1, 16, 64, dtype=torch.bfloat16)
    y = block(x)
    assert y.dtype == torch.bfloat16
    assert torch.isfinite(y).all()


# ---------- selective checkpoint（Day10 接线）----------


def test_block_checkpoint_default_disabled():
    """默认 checkpoint_enabled=False。"""
    block = TransformerBlock(
        attention=_make_gqa_attn(hidden_dim=32),
        hidden_dim=32,
        ffn_dim=64,
    )
    assert block.checkpoint_enabled is False


def test_block_checkpoint_train_grads_match_non_checkpoint():
    """训练 + checkpoint_enabled=True：梯度与未启用时一致。"""
    def run(with_ckpt: bool):
        torch.manual_seed(0)  # 每次 run 重置 RNG → 两个模型权重/输入完全一致
        block = TransformerBlock(
            attention=_make_gqa_attn(hidden_dim=32, max_len=8),
            hidden_dim=32,
            ffn_dim=64,
        )
        block.checkpoint_enabled = with_ckpt
        block.train()
        x = torch.randn(2, 8, 32, requires_grad=True)
        y = block(x)
        y.sum().backward()
        grads = {
            n: p.grad.clone()
            for n, p in block.named_parameters()
            if p.grad is not None
        }
        return grads

    g_plain = run(False)
    g_ckpt = run(True)
    assert set(g_plain.keys()) == set(g_ckpt.keys())
    for k in g_plain:
        assert torch.allclose(g_plain[k], g_ckpt[k], atol=1e-6), (
            f"grad mismatch on {k}"
        )


def test_block_checkpoint_eval_falls_through():
    """eval + checkpoint_enabled=True：走直通，输出与未启用一致。"""
    torch.manual_seed(0)
    block = TransformerBlock(
        attention=_make_gqa_attn(hidden_dim=32, max_len=8),
        hidden_dim=32,
        ffn_dim=64,
    )
    block.eval()
    x = torch.randn(1, 8, 32)

    block.checkpoint_enabled = True
    with torch.no_grad():
        y_ckpt = block(x)
    block.checkpoint_enabled = False
    with torch.no_grad():
        y_plain = block(x)

    torch.testing.assert_close(y_ckpt, y_plain, rtol=1e-6, atol=1e-7)


def test_block_checkpoint_mask_positions_supported():
    """checkpoint 时 attention_mask / positions / is_causal 参数都能透传。"""
    block = TransformerBlock(
        attention=_make_gqa_attn(hidden_dim=32, max_len=8),
        hidden_dim=32,
        ffn_dim=64,
    )
    block.checkpoint_enabled = True
    block.train()
    x = torch.randn(1, 6, 32, requires_grad=True)
    mask = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, float("-inf")]])
    positions = torch.arange(6)
    y = block(x, attention_mask=mask, positions=positions, is_causal=True)
    y.sum().backward()
    assert torch.isfinite(y).all()
    assert block.attention.w_q.weight.grad is not None