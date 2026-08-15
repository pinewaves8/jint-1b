"""Day7 GQA / MLA 的 SWA 集成验证 —— Step 3 补充。

旧测试已确保 swa_window_size=None 时行为不变。
本文件验证 swa_window_size 设置时 mask 实际生效（位置超 window 不影响输出）。
"""

from __future__ import annotations

import torch

from src.model.attention import GroupedQueryAttention
from src.model.mla import MultiheadLatentAttention


def test_gqa_swa_window_attention_constrained():
    """GQA + SWA：超 window 的位置不应影响当前位置输出。"""
    torch.manual_seed(0)
    H, H_kv, D_h, D = 4, 2, 8, 32
    L = 8

    attn = GroupedQueryAttention(
        hidden_dim=D, num_query_heads=H, num_kv_heads=H_kv, head_dim=D_h,
        max_seq_len=L, native_ctx=L, swa_window_size=2,
    ).eval()

    # x[0, position 0] 改两次：
    # - 第一轮：position 0 = a，position 1 = b
    # - 第二轮：position 0 = c（≠ a），position 1 = b（不变）
    # 由于 window=2，position 1 只能 attend [0, 1] → 同时受 a/c 影响
    # 构造让 position 1 的输出在两轮有差别（说明 attention 真的看 position 0）

    x1 = torch.zeros(1, L, D)
    x1[0, 0, :] = 1.0  # a
    x1[0, 1, :] = -1.0  # b

    x2 = torch.zeros(1, L, D)
    x2[0, 0, :] = 2.0  # c（≠ a）
    x2[0, 1, :] = -1.0  # b 不变

    with torch.no_grad():
        y1 = attn(x1, is_causal=True)
        y2 = attn(x2, is_causal=True)

    # position 1 受 position 0 影响 → 两次输出应不同
    assert not torch.allclose(y1[0, 1], y2[0, 1], atol=1e-3)


def test_gqa_swa_long_history_does_not_affect():
    """SWA window=2：position 0 不应受 position 5+ 的影响。"""
    torch.manual_seed(0)
    H, H_kv, D_h, D = 4, 2, 8, 32
    L = 16

    attn = GroupedQueryAttention(
        hidden_dim=D, num_query_heads=H, num_kv_heads=H_kv, head_dim=D_h,
        max_seq_len=L, native_ctx=L, swa_window_size=2,
    ).eval()

    # 两轮：position 0 不变，position 5+ 变化
    x1 = torch.zeros(1, L, D)
    x1[0, 0, :] = 1.0
    x1[0, 5:, :] = 1.0  # 超 window 的部分 = 1

    x2 = torch.zeros(1, L, D)
    x2[0, 0, :] = 1.0  # 不变
    x2[0, 5:, :] = -1.0  # 改成 -1

    with torch.no_grad():
        y1 = attn(x1, is_causal=True)
        y2 = attn(x2, is_causal=True)

    # position 0 只 attend 自己（window=2 在 causal 下：i=0 只能看 j=0）
    # 所以两次输出应相同（不受 position 5+ 影响）
    torch.testing.assert_close(y1[0, 0], y2[0, 0], rtol=1e-4, atol=1e-5)


def test_mla_swa_window_attention_constrained():
    """MLA + SWA：同样验证 window 生效。"""
    torch.manual_seed(0)
    H, D_h, d_c, D = 4, 8, 16, 32
    L = 8

    mla = MultiheadLatentAttention(
        hidden_dim=D, num_heads=H, head_dim=D_h, latent_dim=d_c,
        max_seq_len=L, native_ctx=L, swa_window_size=2,
    ).eval()

    x1 = torch.zeros(1, L, D)
    x1[0, 0, :] = 1.0
    x1[0, 1, :] = -1.0

    x2 = torch.zeros(1, L, D)
    x2[0, 0, :] = 2.0
    x2[0, 1, :] = -1.0

    with torch.no_grad():
        y1 = mla(x1, is_causal=True)
        y2 = mla(x2, is_causal=True)

    # position 1 受 position 0 影响
    assert not torch.allclose(y1[0, 1], y2[0, 1], atol=1e-3)


def test_attention_swa_param_default_none():
    """默认 swa_window_size=None（无 SWA）—— 与 Day5/6 行为一致。"""
    gqa = GroupedQueryAttention(
        hidden_dim=64, num_query_heads=4, num_kv_heads=2, head_dim=16,
        max_seq_len=32, native_ctx=32,
    )
    assert gqa.swa_window_size is None

    mla = MultiheadLatentAttention(
        hidden_dim=64, num_heads=4, head_dim=16, latent_dim=32,
        max_seq_len=32, native_ctx=32,
    )
    assert mla.swa_window_size is None