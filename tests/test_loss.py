"""Day4 NextTokenLoss 测试 —— Step 5。

覆盖：
- 基础 uniform 模式与 torch.nn.CrossEntropyLoss 数值对齐
- doc_length 加权：loss 不等于 uniform，权重公式正确
- source 反比加权：loss 不等于 uniform，小语种上调
- ignore_index 行为：mask 掉的位置 loss=0 contribution
- 模式错误用法：缺 doc_lengths 时 raise
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from src.train.loss import NextTokenLoss


# ---------- 工具 ----------


def _make_inputs(B=2, L=4, V=10, seed=42):
    """构造 logits + targets。"""
    torch.manual_seed(seed)
    logits = torch.randn(B, L, V, requires_grad=True)
    targets = torch.randint(0, V, (B, L))
    return logits, targets


# ---------- uniform 模式 ----------


def test_uniform_matches_torch_ce():
    """uniform 模式应与 torch.nn.CrossEntropyLoss(reduction='mean') 数值一致。"""
    logits, targets = _make_inputs()
    loss_fn = NextTokenLoss()

    ours = loss_fn(logits, targets)
    ref = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))

    assert torch.allclose(ours, ref, atol=1e-5)


def test_uniform_ignore_index_mask():
    """ignore_index 位置 loss 不贡献。"""
    B, L, V = 2, 4, 5
    logits = torch.randn(B, L, V)
    targets = torch.randint(0, V, (B, L))
    # 把某些位置设为 ignore
    targets[0, 0] = -100
    targets[1, 2] = -100

    loss_fn = NextTokenLoss(ignore_index=-100)
    loss = loss_fn(logits, targets)

    # 手算：忽略 (0,0) 和 (1,2)，其余 6 个位置
    logits_flat = logits.reshape(-1, V)
    targets_flat = targets.reshape(-1)
    mask = targets_flat != -100
    expected = F.cross_entropy(
        logits_flat, targets_flat, ignore_index=-100, reduction="sum"
    ) / mask.sum().float()

    assert torch.allclose(loss, expected, atol=1e-5)


def test_uniform_ignore_eos_when_32000():
    """Day4 默认不 ignore EOS（与 packing 约定一致）；显式传 32000 时 mask EOS。"""
    B, L = 2, 4
    # V 需要 ≥ 32001，但我们只用前 5 个 token；让 vocab 大点
    logits = torch.randn(B, L, 32001)
    targets = torch.tensor(
        [[10, 20, 32000, 30], [40, 32000, 50, 60]]
    )

    # 默认（ignore_index=-100）：EOS 不 mask
    loss_default = NextTokenLoss()(logits, targets)

    # 显式 ignore 32000：mask EOS
    loss_ignore_eos = NextTokenLoss(ignore_index=32000)(logits, targets)

    # 两种 loss 数值不同（因有效 token 数变了）
    assert not torch.allclose(loss_default, loss_ignore_eos)
    # ignore EOS 后 EOS 位置不贡献
    # 期望：手算 (4*2 - 3 个 EOS) = 5 个有效 token 的 CE
    logits_flat = logits.reshape(-1, 32001)
    targets_flat = targets.reshape(-1)
    mask = targets_flat != 32000
    expected = F.cross_entropy(
        logits_flat, targets_flat, ignore_index=32000, reduction="sum"
    ) / mask.sum().float()
    assert torch.allclose(loss_ignore_eos, expected, atol=1e-5)


# ---------- doc_length 加权 ----------


def test_doc_weighted_changes_loss():
    """doc_length 加权应改变 loss 数值。"""
    logits, targets = _make_inputs()
    doc = torch.tensor(
        [
            [1, 1, 1, 1],   # 全短
            [100, 100, 100, 100],  # 全长
        ],
        dtype=torch.float32,
    )

    loss_uniform = NextTokenLoss()(logits, targets)
    loss_weighted = NextTokenLoss(weight_by_doc_length=True)(
        logits, targets, doc_lengths=doc
    )

    assert not torch.allclose(loss_uniform, loss_weighted)


def test_doc_weighted_long_doc_higher_loss():
    """加权后，长 doc 的位置应贡献更高的 weight。

    通过构造极端情况验证：
    - batch_a: 长 doc 的 token 难预测（logit 概率低），短 doc 的 token 好预测
    - batch_b: 反过来
    - 加权 loss 应该倾向于让 batch_a 的 loss > batch_b 的 loss
    """
    B, L, V = 1, 4, 5
    # targets 全是 0（class 0）
    targets = torch.zeros(B, L, dtype=torch.long)

    # batch_a: 长 doc 位置 logits 很低（难预测），短 doc logits 高
    # 用 softmax 概率构造：长 doc 位置 logit[0] 小，短 doc logit[0] 大
    logits_a = torch.tensor([[[-5.0, 1, 1, 1, 1], [5.0, 1, 1, 1, 1],
                              [-5.0, 1, 1, 1, 1], [5.0, 1, 1, 1, 1]]])
    # 反过来
    logits_b = torch.tensor([[[5.0, 1, 1, 1, 1], [-5.0, 1, 1, 1, 1],
                              [5.0, 1, 1, 1, 1], [-5.0, 1, 1, 1, 1]]])
    # doc_lengths：长 doc=100，短 doc=10
    doc = torch.tensor([[100.0, 10.0, 100.0, 10.0]])

    # 加权：长 doc 难预测位置应该 loss 更大
    loss_fn = NextTokenLoss(weight_by_doc_length=True)
    loss_a = loss_fn(logits_a, targets, doc_lengths=doc)
    loss_b = loss_fn(logits_b, targets, doc_lengths=doc)

    # batch_a 的 loss 应该 > batch_b（因为长 doc 难预测）
    assert loss_a > loss_b


def test_doc_weighted_requires_doc_lengths():
    """weight_by_doc_length=True 但不传 doc_lengths 应抛错。"""
    logits, targets = _make_inputs()
    loss_fn = NextTokenLoss(weight_by_doc_length=True)

    with pytest.raises(ValueError, match="doc_lengths"):
        loss_fn(logits, targets)


def test_doc_weighted_all_zero_doc():
    """doc_lengths 全为 0（异常输入）：退化为常数 weight=1，不崩。"""
    logits, targets = _make_inputs()
    doc = torch.zeros_like(targets, dtype=torch.float32)

    loss_weighted = NextTokenLoss(weight_by_doc_length=True)(
        logits, targets, doc_lengths=doc
    )
    loss_uniform = NextTokenLoss()(logits, targets)

    # doc=0 时 w_doc=1 → 与 uniform 等价
    assert torch.allclose(loss_weighted, loss_uniform, atol=1e-5)


def test_doc_weighted_shape_mismatch_raises():
    """doc_lengths shape 与 logits 不对齐应抛错。"""
    logits, targets = _make_inputs(B=2, L=4, V=10)
    doc = torch.zeros(2, 8, dtype=torch.float32)  # wrong L

    loss_fn = NextTokenLoss(weight_by_doc_length=True)
    with pytest.raises(ValueError, match="shape"):
        loss_fn(logits, targets, doc_lengths=doc)


# ---------- source 反比加权 ----------


def test_source_weighted_changes_loss():
    """source 反比加权应改变 loss 数值。"""
    logits, targets = _make_inputs()
    source_ids = torch.tensor([0, 1], dtype=torch.long)
    ratios = {0: 0.8, 1: 0.2}  # source 1 是小语种

    loss_uniform = NextTokenLoss()(logits, targets)
    loss_weighted = NextTokenLoss(source_ratios=ratios)(
        logits, targets, source_ids=source_ids
    )

    assert not torch.allclose(loss_uniform, loss_weighted)


def test_source_weighted_small_lang_upweighted():
    """小语种（比例小）的行应贡献更高 weight。"""
    B, L, V = 2, 4, 5
    targets = torch.zeros(B, L, dtype=torch.long)

    # 让 source 0 的 logits 很好预测（小 loss），source 1 很难预测
    logits = torch.tensor(
        [
            [[5.0, 1, 1, 1, 1]] * L,  # source 0: 好预测
            [[-5.0, 1, 1, 1, 1]] * L,  # source 1: 难预测
        ]
    )
    source_ids = torch.tensor([0, 1], dtype=torch.long)
    ratios = {0: 0.8, 1: 0.2}  # source 1 是小语种

    loss_uniform = NextTokenLoss()(logits, targets)
    loss_weighted = NextTokenLoss(source_ratios=ratios)(
        logits, targets, source_ids=source_ids
    )

    # source 1（难 + 小语种）应被上调 → loss_weighted 应大于 loss_uniform
    assert loss_weighted > loss_uniform


def test_source_weighted_requires_source_ids():
    """source_ratios 设了但不传 source_ids 应抛错。"""
    logits, targets = _make_inputs()
    loss_fn = NextTokenLoss(source_ratios={0: 0.5, 1: 0.5})

    with pytest.raises(ValueError, match="source_ids"):
        loss_fn(logits, targets)


# ---------- 梯度 ----------


def test_loss_backward():
    """loss 必须支持 backward()。"""
    logits, targets = _make_inputs()
    loss_fn = NextTokenLoss()

    loss = loss_fn(logits, targets)
    loss.backward()

    assert logits.grad is not None
    assert logits.grad.shape == logits.shape


def test_loss_backward_with_doc_weighted():
    """doc_length 加权模式下 backward 正常。"""
    logits, targets = _make_inputs()
    doc = torch.rand(2, 4) * 100
    loss_fn = NextTokenLoss(weight_by_doc_length=True)

    loss = loss_fn(logits, targets, doc_lengths=doc)
    loss.backward()

    assert logits.grad is not None
    assert logits.grad.shape == logits.shape