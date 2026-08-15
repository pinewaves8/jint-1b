"""Day5 RoPE 测试 —— Step 2。

覆盖：
- 基础：cos/sin cache shape 正确、inv_freq 分段
- RoPE forward：shape 保持、dtype 保持
- 数值：q=0 时旋转后 q=0；k=0 同理
- 旋转不改变模长：||q_rot|| == ||q||（RoPE 性质）
- 位置 0 不旋转（cos=1, sin=0）：q_rot ≈ q
- 外推：max_seq_len > native_ctx 时仍能正确处理 32k 位置
- 显式 positions 支持（训练时 KV cache 推理需要）
- 异常：head_dim 奇数、max_seq_len < native_ctx、q/k head_dim 不匹配
- 梯度：backward 通过
"""

from __future__ import annotations

import math

import pytest
import torch

from src.model.rope import RotaryEmbedding


# ---------- 基础 ----------


def test_rope_init_basic():
    """基础构造：cos/sin cache shape 正确。"""
    rope = RotaryEmbedding(head_dim=64, max_seq_len=8192, native_ctx=8192)
    assert rope.cos_cache.shape == (8192, 64)
    assert rope.sin_cache.shape == (8192, 64)


def test_rope_inv_freq_shape():
    """inv_freq shape = (head_dim/2,)。"""
    rope = RotaryEmbedding(head_dim=64)
    assert rope.inv_freq.shape == (32,)


def test_rope_invalid_head_dim_raises():
    """head_dim 奇数应抛错（RoPE 需要 2i 配对）。"""
    with pytest.raises(ValueError, match="even"):
        RotaryEmbedding(head_dim=63)


def test_rope_max_lt_native_raises():
    """max_seq_len < native_ctx 应抛错（外推目标比原生 ctx 小 = 退化）。"""
    with pytest.raises(ValueError, match="must be >="):
        RotaryEmbedding(head_dim=64, max_seq_len=4096, native_ctx=8192)


# ---------- forward ----------


def test_rope_forward_shape():
    """forward 输出 shape = input shape。"""
    rope = RotaryEmbedding(head_dim=64, max_seq_len=512, native_ctx=512)
    q = torch.randn(2, 8, 16, 64)  # (B, H_q, L, D)
    k = torch.randn(2, 2, 16, 64)  # (B, H_kv, L, D)
    q_rot, k_rot = rope(q, k)

    assert q_rot.shape == q.shape
    assert k_rot.shape == k.shape


def test_rope_forward_dtype_preserved():
    """BF16 输入 → BF16 输出。"""
    rope = RotaryEmbedding(head_dim=64, max_seq_len=512, native_ctx=512)
    q = torch.randn(2, 4, 16, 64, dtype=torch.bfloat16)
    k = torch.randn(2, 4, 16, 64, dtype=torch.bfloat16)
    q_rot, k_rot = rope(q, k)
    assert q_rot.dtype == torch.bfloat16
    assert k_rot.dtype == torch.bfloat16


def test_rope_zero_input_stays_zero():
    """q=k=0 时旋转后仍为 0（0 向量旋转是它本身）。"""
    rope = RotaryEmbedding(head_dim=64, max_seq_len=512, native_ctx=512)
    q = torch.zeros(1, 2, 8, 64)
    k = torch.zeros(1, 2, 8, 64)
    q_rot, k_rot = rope(q, k)
    assert torch.allclose(q_rot, torch.zeros_like(q_rot))
    assert torch.allclose(k_rot, torch.zeros_like(k_rot))


def test_rope_position_zero_identity():
    """位置 0 处 cos=1, sin=0 → q_rot ≈ q（数值误差范围内）。"""
    rope = RotaryEmbedding(head_dim=64, max_seq_len=512, native_ctx=512)
    # 让 positions = [0]
    q = torch.randn(1, 1, 1, 64)
    k = torch.randn(1, 1, 1, 64)
    positions = torch.tensor([0])
    q_rot, k_rot = rope(q, k, positions=positions)
    torch.testing.assert_close(q_rot, q, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(k_rot, k, rtol=1e-5, atol=1e-6)


def test_rope_preserves_norm():
    """RoTE 不改变向量模长（旋转的几何性质）。"""
    rope = RotaryEmbedding(head_dim=64, max_seq_len=512, native_ctx=512)
    q = torch.randn(2, 4, 16, 64)
    k = torch.randn(2, 4, 16, 64)
    q_rot, k_rot = rope(q, k)

    q_norm = q.float().norm(dim=-1)
    q_rot_norm = q_rot.float().norm(dim=-1)
    torch.testing.assert_close(q_norm, q_rot_norm, rtol=1e-4, atol=1e-5)

    k_norm = k.float().norm(dim=-1)
    k_rot_norm = k_rot.float().norm(dim=-1)
    torch.testing.assert_close(k_norm, k_rot_norm, rtol=1e-4, atol=1e-5)


# ---------- 显式 positions ----------


def test_rope_explicit_positions():
    """显式传 positions：可支持任意位置索引（KV cache 推理需要）。"""
    rope = RotaryEmbedding(head_dim=64, max_seq_len=1024, native_ctx=1024)
    # positions = [100, 200, 300]（非连续）
    q = torch.randn(1, 1, 3, 64)
    k = torch.randn(1, 1, 3, 64)
    positions = torch.tensor([100, 200, 300])
    q_rot, k_rot = rope(q, k, positions=positions)

    assert q_rot.shape == q.shape

    # 对比：手动算 position=100 处的 RoPE
    cos_100 = rope.cos_cache[100]
    sin_100 = rope.sin_cache[100]
    q_at_100 = q[:, :, 0:1, :]
    # _rotate_half
    D = q.shape[-1]
    x1 = q_at_100[..., : D // 2]
    x2 = q_at_100[..., D // 2 :]
    q_rotated = torch.cat([-x2, x1], dim=-1)
    expected_q0 = (q_at_100.float() * cos_100 + q_rotated.float() * sin_100).to(q.dtype)

    torch.testing.assert_close(q_rot[:, :, 0:1, :], expected_q0, rtol=1e-5, atol=1e-6)


def test_rope_positions_outside_cache_raises():
    """positions 超出 max_seq_len 应抛 IndexError。"""
    rope = RotaryEmbedding(head_dim=64, max_seq_len=128, native_ctx=128)
    q = torch.randn(1, 1, 1, 64)
    positions = torch.tensor([999])  # out of range
    with pytest.raises(IndexError):
        rope(q, q, positions=positions)


# ---------- 外推 ----------


def test_rope_extrapolation_to_32k():
    """原生 8192 → 32k 外推：能处理位置 16384, 32767 等。"""
    rope = RotaryEmbedding(
        head_dim=64, max_seq_len=32768, native_ctx=8192
    )
    q = torch.randn(1, 1, 1, 64)
    k = torch.randn(1, 1, 1, 64)
    # 32k 范围内的位置
    for pos in [8191, 8192, 16384, 32767]:
        positions = torch.tensor([pos])
        q_rot, k_rot = rope(q, k, positions=positions)
        # 模长保持
        q_norm = q.float().norm(dim=-1)
        q_rot_norm = q_rot.float().norm(dim=-1)
        torch.testing.assert_close(q_norm, q_rot_norm, rtol=1e-3, atol=1e-4)


def test_rope_yarn_inv_freq_differs_from_base():
    """YaRN 模式下 inv_freq 不等于标准 RoPE inv_freq（外推生效）。"""
    rope_native = RotaryEmbedding(
        head_dim=64, max_seq_len=8192, native_ctx=8192
    )
    rope_yarn = RotaryEmbedding(
        head_dim=64, max_seq_len=32768, native_ctx=8192
    )
    # YaRN 在低频维度（高 wavelength）应与 native 不同
    # 高频（head_dim 前几对）→ 几乎相同
    # 低频（head_dim 后几对）→ yarn 应变小（inv_freq 变小 = 波长变长 = 等价于位置变小）
    assert not torch.allclose(rope_native.inv_freq, rope_yarn.inv_freq)
    # 低频位置（head_dim/2 - 1）差异最大
    assert rope_yarn.inv_freq[-1] < rope_native.inv_freq[-1]


def test_rope_no_extrapolation_uses_base():
    """max_seq_len == native_ctx 时退化为标准 RoPE（YaRN ramp=0）。"""
    rope = RotaryEmbedding(
        head_dim=64, max_seq_len=8192, native_ctx=8192
    )
    # 标准 RoPE inv_freq[i] = 1 / theta^(2i/d)
    expected_inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, 64, 2).float() / 64)
    )
    torch.testing.assert_close(
        rope.inv_freq, expected_inv_freq, rtol=1e-5, atol=1e-6
    )


# ---------- 异常 ----------


def test_rope_q_head_dim_mismatch_raises():
    """q last dim 不等于 head_dim 应抛错。"""
    rope = RotaryEmbedding(head_dim=64)
    q = torch.randn(2, 4, 16, 32)  # D=32, but rope.head_dim=64
    k = torch.randn(2, 4, 16, 64)
    with pytest.raises(ValueError, match="head_dim"):
        rope(q, k)


def test_rope_k_head_dim_mismatch_raises():
    """k last dim 不等于 head_dim 应抛错。"""
    rope = RotaryEmbedding(head_dim=64)
    q = torch.randn(2, 4, 16, 64)
    k = torch.randn(2, 4, 16, 32)
    with pytest.raises(ValueError, match="head_dim"):
        rope(q, k)


# ---------- 梯度 ----------


def test_rope_backward():
    """RoPE 不引入可训练参数，但 q/k 应支持 backward（输入梯度正确）。"""
    rope = RotaryEmbedding(head_dim=64)
    q = torch.randn(1, 2, 4, 64, requires_grad=True)
    k = torch.randn(1, 2, 4, 64, requires_grad=True)
    q_rot, k_rot = rope(q, k)
    # 对 q_rot 求和再 backward
    q_rot.sum().backward()
    assert q.grad is not None
    assert q.grad.shape == q.shape


def test_rope_no_trainable_params():
    """RoPE 应无训练参数（只有 buffer）。"""
    rope = RotaryEmbedding(head_dim=64)
    params = list(rope.parameters())
    assert len(params) == 0
    # buffer 至少包含 cos_cache/sin_cache/inv_freq
    buffers = list(rope.named_buffers())
    buffer_names = {n for n, _ in buffers}
    assert "cos_cache" in buffer_names
    assert "sin_cache" in buffer_names
    assert "inv_freq" in buffer_names


def test_rope_extra_repr():
    """extra_repr 包含关键信息（debug 用）。"""
    rope = RotaryEmbedding(head_dim=64, max_seq_len=32768, native_ctx=8192)
    s = rope.extra_repr()
    assert "64" in s
    assert "32768" in s
    assert "8192" in s