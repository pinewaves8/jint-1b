"""Day7 SWA 测试 —— Step 1。

覆盖：
- sliding_window_causal_mask：基础 shape、causal、window、window=None、window>=L
- LayeredHybridSWA：get_window_size、异常（gap、overlap、未覆盖 0）
- 集成：CLAUDE.md 锁定的 26 层配置（13 SWA + 13 global）
"""

from __future__ import annotations

import pytest
import torch

from src.model.swa import LayeredHybridSWA, sliding_window_causal_mask


# ---------- sliding_window_causal_mask ----------


def test_mask_basic_shape():
    """mask shape = (L_q, L_k)。"""
    mask = sliding_window_causal_mask(4, 6, window_size=8, device="cpu")
    assert mask.shape == (4, 6)


def test_mask_window_none_equals_pure_causal():
    """window_size=None 应等价于纯 causal mask。"""
    mask_swa = sliding_window_causal_mask(4, 4, window_size=None)
    mask_pure = torch.triu(
        torch.full((4, 4), float("-inf")), diagonal=1
    )
    torch.testing.assert_close(mask_swa, mask_pure, rtol=1e-7, atol=1e-9)


def test_mask_window_larger_than_l_equals_causal():
    """window_size >= L 时退化为 causal（window mask 全 0）。"""
    mask = sliding_window_causal_mask(4, 4, window_size=10)
    expected = torch.triu(
        torch.full((4, 4), float("-inf")), diagonal=1
    )
    torch.testing.assert_close(mask, expected, rtol=1e-7, atol=1e-9)


def test_mask_window_2_only_attend_self_and_prev():
    """window_size=2：每个 query 只能 attend 自己 + 前一个（位置 [i-1, i]）。"""
    L = 5
    mask = sliding_window_causal_mask(L, L, window_size=2)

    # 手算：valid iff (j <= i) and (i - j < 2)
    # 即 i - 1 <= j <= i
    for i in range(L):
        for j in range(L):
            valid = (j <= i) and (i - j < 2)
            actual = mask[i, j].item()
            if valid:
                assert actual == 0.0, f"({i},{j}) should be valid, got {actual}"
            else:
                assert actual == float("-inf"), f"({i},{j}) should be masked, got {actual}"


def test_mask_window_3():
    """window_size=3：每个 query 只能 attend 自己 + 前 2 个。"""
    L = 6
    mask = sliding_window_causal_mask(L, L, window_size=3)

    # 验证对角线以上（causal）+ 距离 > 2 的位置被 mask
    for i in range(L):
        for j in range(L):
            valid = (j <= i) and (i - j < 3)
            actual = mask[i, j].item()
            if valid:
                assert actual == 0.0, f"({i},{j}) should be valid, got {actual}"
            else:
                assert actual == float("-inf"), f"({i},{j}) should be masked, got {actual}"


def test_mask_window_1_only_self():
    """window_size=1：每个 query 只能 attend 自己（只看当前位置）。"""
    L = 4
    mask = sliding_window_causal_mask(L, L, window_size=1)

    # 只有 (i, i) 是 valid
    for i in range(L):
        for j in range(L):
            valid = (i == j)
            actual = mask[i, j].item()
            if valid:
                assert actual == 0.0, f"({i},{j}) should be valid, got {actual}"
            else:
                assert actual == float("-inf"), f"({i},{j}) should be masked, got {actual}"


def test_mask_dtype_preserved():
    """dtype 参数保留。"""
    mask = sliding_window_causal_mask(4, 4, window_size=2, dtype=torch.bfloat16)
    assert mask.dtype == torch.bfloat16

    mask_fp32 = sliding_window_causal_mask(4, 4, window_size=2)
    assert mask_fp32.dtype == torch.float32


def test_mask_cached_returns_same_object():
    """同参数多次调用返回同一对象（lru_cache 命中，26 层同窗口共享一份 mask）。"""
    m1 = sliding_window_causal_mask(8, 8, window_size=4096, device="cpu", dtype=torch.float32)
    m2 = sliding_window_causal_mask(8, 8, window_size=4096, device="cpu", dtype=torch.float32)
    assert m1 is m2


def test_mask_cache_key_differs_by_window():
    """不同 window_size 产生不同缓存项（互不影响）。"""
    m_a1 = sliding_window_causal_mask(8, 8, window_size=2, device="cpu", dtype=torch.float32)
    m_b1 = sliding_window_causal_mask(8, 8, window_size=4, device="cpu", dtype=torch.float32)
    m_a2 = sliding_window_causal_mask(8, 8, window_size=2, device="cpu", dtype=torch.float32)
    assert m_a1 is m_a2  # 同 window 命中
    assert m_a1 is not m_b1  # 不同 window 不同对象
    # 且语义正确：window=2 比 window=4 多 mask 位置
    assert m_b1[2, 0].item() == 0.0  # window=4: i=2 可 attend j=0（距离 2 < 4）
    assert m_a1[2, 0].item() == float("-inf")  # window=2: 距离 2 >= 2 → masked


def test_mask_device():
    """device 参数保留。"""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    mask = sliding_window_causal_mask(4, 4, window_size=2, device="cuda")
    assert mask.device.type == "cuda"


def test_mask_cross_attention_lq_lt_lk():
    """cross-attention (L_q != L_k)：L_q < L_k 应正确处理。"""
    # L_q=2, L_k=4：query 只能 attend 到位置 [0, 1] 的 key（causal）
    mask = sliding_window_causal_mask(2, 4, window_size=4)
    # 全部 causal（window=4 >= L_k=4）+ 距离限制
    # i=0: j > 0 → -inf
    # i=1: j > 1 → -inf
    assert mask[0, 0].item() == 0.0
    assert mask[0, 1].item() == float("-inf")
    assert mask[0, 2].item() == float("-inf")
    assert mask[1, 0].item() == 0.0
    assert mask[1, 1].item() == 0.0
    assert mask[1, 2].item() == float("-inf")


def test_mask_invalid_window_size_raises():
    """window_size <= 0 应抛错。"""
    with pytest.raises(ValueError, match="positive"):
        sliding_window_causal_mask(4, 4, window_size=0)


# ---------- LayeredHybridSWA ----------


def test_layered_basic_get_window_size():
    """基础：layer index 落在对应区间返回该 window size。"""
    cfg = LayeredHybridSWA([(0, 13, 4096), (13, 26, None)])
    assert cfg.get_window_size(0) == 4096
    assert cfg.get_window_size(12) == 4096
    assert cfg.get_window_size(13) is None
    assert cfg.get_window_size(25) is None


def test_layered_claude_md_config():
    """CLAUDE.md 锁定的 1B 配置：26 层，前 13 层 SWA w=4096，后 13 层 global。"""
    cfg = LayeredHybridSWA([(0, 13, 4096), (13, 26, None)])
    assert cfg.total_layers == 26
    # 0-12: SWA
    for i in range(13):
        assert cfg.get_window_size(i) == 4096
    # 13-25: global
    for i in range(13, 26):
        assert cfg.get_window_size(i) is None


def test_layered_single_layer_global():
    """单层全 global。"""
    cfg = LayeredHybridSWA([(0, 26, None)])
    for i in range(26):
        assert cfg.get_window_size(i) is None


def test_layered_multiple_buckets():
    """多层不同 window size。"""
    cfg = LayeredHybridSWA(
        [(0, 6, 512), (6, 13, 2048), (13, 20, 4096), (20, 26, None)]
    )
    assert cfg.get_window_size(0) == 512
    assert cfg.get_window_size(5) == 512
    assert cfg.get_window_size(6) == 2048
    assert cfg.get_window_size(13) == 4096
    assert cfg.get_window_size(20) is None
    assert cfg.get_window_size(25) is None


def test_layered_unordered_layers_accepted():
    """输入乱序时内部排序。"""
    cfg = LayeredHybridSWA([(13, 26, None), (0, 13, 4096)])  # 故意乱序
    assert cfg.get_window_size(5) == 4096
    assert cfg.get_window_size(20) is None


def test_layered_out_of_range_raises():
    """layer_idx 超出 [0, total_layers) 应抛错。"""
    cfg = LayeredHybridSWA([(0, 13, 4096), (13, 26, None)])
    with pytest.raises(ValueError, match="out of range"):
        cfg.get_window_size(-1)
    with pytest.raises(ValueError, match="out of range"):
        cfg.get_window_size(26)


def test_layered_empty_raises():
    """空 layers 列表应抛错。"""
    with pytest.raises(ValueError, match="non-empty"):
        LayeredHybridSWA([])


def test_layered_no_coverage_at_zero_raises():
    """layers 未覆盖 layer 0 应抛错。"""
    with pytest.raises(ValueError, match="must start at 0"):
        LayeredHybridSWA([(5, 10, 4096)])


def test_layered_overlap_raises():
    """layers 之间重叠应抛错。"""
    with pytest.raises(ValueError, match="overlap"):
        LayeredHybridSWA([(0, 10, 4096), (5, 15, None)])


def test_layered_gap_raises():
    """layers 之间有 gap 应抛错。"""
    with pytest.raises(ValueError, match="gap"):
        LayeredHybridSWA([(0, 10, 4096), (15, 26, None)])


def test_layered_invalid_window_raises():
    """window_size <= 0 应抛错。"""
    with pytest.raises(ValueError, match="invalid window_size"):
        LayeredHybridSWA([(0, 10, 0)])
    with pytest.raises(ValueError, match="invalid window_size"):
        LayeredHybridSWA([(0, 10, -1)])


def test_layered_invalid_range_raises():
    """end <= start 应抛错。用 (0, 0, ...) 避免被"必须从 0 开始"先触发。"""
    with pytest.raises(ValueError, match="end <= start"):
        LayeredHybridSWA([(0, 0, 4096)])


def test_layered_repr():
    """repr 包含关键信息。"""
    cfg = LayeredHybridSWA([(0, 13, 4096), (13, 26, None)])
    s = repr(cfg)
    assert "[0, 13)" in s
    assert "w=4096" in s
    assert "[13, 26)" in s
    assert "global" in s


# ---------- mask 数值正确性（与外部 causal 对照）----------


def test_mask_attention_softmax_only_valid_positions():
    """验证 mask 应用后 attention softmax 只在 valid 位置有非零概率。"""
    L = 4
    window = 2
    # 构造 mask
    mask = sliding_window_causal_mask(L, L, window_size=window)
    # 模拟 attention logits 全 0
    logits = torch.zeros(L, L) + mask
    # softmax 后 valid 位置概率均等，masked 位置为 0
    probs = torch.softmax(logits, dim=-1)

    for i in range(L):
        # valid positions: [max(0, i - window + 1), i] → 共 window 个
        valid_start = max(0, i - window + 1)
        n_valid = i - valid_start + 1
        expected = 1.0 / n_valid

        for j in range(L):
            if valid_start <= j <= i:
                torch.testing.assert_close(
                    probs[i, j], torch.tensor(expected), rtol=1e-5, atol=1e-6
                )
            else:
                assert probs[i, j].item() == 0.0