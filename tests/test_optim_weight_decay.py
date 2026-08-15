"""Day9 Step 2 —— weight_decay 测试。"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.optim.weight_decay import (
    DEFAULT_NO_DECAY_PATTERNS,
    get_param_groups_summary,
    split_param_groups,
)


class _TinyModel(nn.Module):
    """用于测试的微型模型：embed + norm + bias + linear。"""

    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(100, 32)
        self.attn_norm = nn.RMSNorm(32)
        self.ffn_norm = nn.RMSNorm(32)
        self.attn_q = nn.Linear(32, 32, bias=True)
        self.attn_k = nn.Linear(32, 32, bias=False)
        self.ffn_w_gate = nn.Linear(32, 64, bias=False)
        self.ffn_w_up = nn.Linear(32, 64, bias=False)
        self.ffn_w_down = nn.Linear(64, 32, bias=False)
        self.lm_head = nn.Linear(32, 100, bias=False)


# ---------- 默认 no_decay 模式 ----------


def test_default_no_decay_patterns_covers_essential():
    """默认 no_decay 模式应包含 embed_tokens / norm / bias / lm_head。"""
    patterns_str = " ".join(DEFAULT_NO_DECAY_PATTERNS)
    assert "bias" in patterns_str
    assert "norm" in patterns_str
    assert "embed_tokens" in patterns_str
    assert "lm_head" in patterns_str


# ---------- split_param_groups 基础分组 ----------


def test_split_groups_separates_decay_and_no_decay():
    """默认规则下，应把 embed / norm / bias / lm_head 划为 no_decay。"""
    model = _TinyModel()
    groups = split_param_groups(model, weight_decay=0.1)

    assert len(groups) == 2
    assert groups[0]["weight_decay"] == 0.1
    assert groups[1]["weight_decay"] == 0.0

    # 取出每组参数的 id 集合
    decay_ids = {id(p) for p in groups[0]["params"]}
    no_decay_ids = {id(p) for p in groups[1]["params"]}

    # embed_tokens.weight 应该在 no_decay
    assert id(model.embed_tokens.weight) in no_decay_ids
    # attn_norm.weight 应该在 no_decay
    assert id(model.attn_norm.weight) in no_decay_ids
    # attn_q.bias 应该在 no_decay
    assert id(model.attn_q.bias) in no_decay_ids
    # lm_head.weight 应该在 no_decay
    assert id(model.lm_head.weight) in no_decay_ids

    # attn_q.weight 应该在 decay
    assert id(model.attn_q.weight) in decay_ids
    # attn_k.weight（无 bias）应该在 decay
    assert id(model.attn_k.weight) in decay_ids
    # ffn_w_gate.weight 应该在 decay
    assert id(model.ffn_w_gate.weight) in decay_ids


def test_split_groups_no_param_lost():
    """decay + no_decay 参数并集 = 模型所有 requires_grad 参数。"""
    model = _TinyModel()
    groups = split_param_groups(model, weight_decay=0.1)

    all_group_ids = {id(p) for g in groups for p in g["params"]}
    all_model_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert all_group_ids == all_model_ids


def test_split_groups_skips_frozen_parameters():
    """requires_grad=False 的参数不应出现在任何组。"""
    model = _TinyModel()
    # 冻结 embed
    model.embed_tokens.weight.requires_grad = False

    groups = split_param_groups(model, weight_decay=0.1)
    all_group_ids = {id(p) for g in groups for p in g["params"]}
    assert id(model.embed_tokens.weight) not in all_group_ids


def test_split_groups_custom_no_decay_names():
    """custom_no_decay_names 可把额外参数加入 no_decay。"""
    model = _TinyModel()
    # 强制把 attn_q.weight 也归为 no_decay
    groups = split_param_groups(
        model, weight_decay=0.1, custom_no_decay_names=["attn_q"]
    )

    no_decay_ids = {id(p) for p in groups[1]["params"]}
    assert id(model.attn_q.weight) in no_decay_ids


def test_split_groups_zero_weight_decay_keeps_all():
    """weight_decay=0 时，所有参数归入第一组（虽然 wd=0 也不变）。"""
    model = _TinyModel()
    groups = split_param_groups(model, weight_decay=0.0)
    # 即使 wd=0，分类仍按规则分组
    assert groups[0]["weight_decay"] == 0.0
    assert groups[1]["weight_decay"] == 0.0
    # 所有 requires_grad 参数都进组
    all_group_ids = {id(p) for g in groups for p in g["params"]}
    all_model_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert all_group_ids == all_model_ids


def test_split_groups_negative_weight_decay_raises():
    """weight_decay < 0 应抛错。"""
    model = _TinyModel()
    try:
        split_param_groups(model, weight_decay=-0.1)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


# ---------- 与 optimizer 集成 ----------


def test_split_groups_works_with_sgd():
    """split_param_groups 产生的 dict 应能直接喂给 torch.optim.SGD。"""
    from torch.optim import SGD

    model = _TinyModel()
    groups = split_param_groups(model, weight_decay=0.1)
    optimizer = SGD(groups, lr=1e-3)
    assert len(optimizer.param_groups) == 2


def test_split_groups_weight_decay_actually_applied():
    """验证 weight_decay 实际生效：no_decay 组的参数衰减应慢于 decay 组。"""
    from torch.optim import SGD

    model = _TinyModel()
    groups = split_param_groups(model, weight_decay=0.5)
    # lr=1.0, grad=0 → SGD with wd: param -= lr * (grad + wd * param) = param * (1 - lr*wd)
    # param *= (1 - 1.0 * 0.5) = 0.5 * param
    optimizer = SGD(groups, lr=1.0)

    # 让所有参数都有 grad（设为 0，只看 wd 影响）
    for p in model.parameters():
        p.grad = torch.zeros_like(p)

    # 记录更新前
    embed_before = model.embed_tokens.weight.clone()
    attn_q_weight_before = model.attn_q.weight.clone()

    optimizer.step()

    # embed（no_decay 组，wd=0）：不应变化
    assert torch.equal(model.embed_tokens.weight, embed_before)
    # attn_q.weight（decay 组，wd=0.5, lr=1.0）：应缩小 0.5 倍
    expected = attn_q_weight_before * 0.5
    assert torch.allclose(model.attn_q.weight, expected, atol=1e-6)


# ---------- summary 函数 ----------


def test_summary_classifies_parameters():
    """get_param_groups_summary 应正确分类。"""
    model = _TinyModel()
    summary = get_param_groups_summary(model)

    assert summary["embed"] == model.embed_tokens.weight.numel()
    assert summary["norm"] == model.attn_norm.weight.numel() + model.ffn_norm.weight.numel()
    assert summary["bias"] == model.attn_q.bias.numel()
    assert summary["lm_head"] == model.lm_head.weight.numel()
    # other 包含 attn_q.weight + attn_k.weight + 3 个 ffn weights
    expected_other = sum(
        m.weight.numel()
        for m in [model.attn_q, model.attn_k, model.ffn_w_gate, model.ffn_w_up, model.ffn_w_down]
    )
    assert summary["other"] == expected_other


def test_summary_counts_frozen():
    """冻结参数计入 frozen 分类。"""
    model = _TinyModel()
    model.attn_q.weight.requires_grad = False
    summary = get_param_groups_summary(model)
    assert summary["frozen"] == model.attn_q.weight.numel()


# ---------- 真实模型集成（Day8 Transformer1B） ----------


def test_split_groups_with_1b_model_smoke():
    """用真实的 1B 配置 Transformer 跑一次 split，应正常分类。"""
    from src.model.transformer import Base1BConfig, Transformer1B

    cfg = Base1BConfig(
        vocab_size=32006,  # BPE 32000 + 6 special
        hidden_dim=64,
        head_dim=16,  # 64 / 4 = 16
        num_layers=2,
        num_query_heads=4,
        num_kv_heads=2,
        ffn_dim=128,
        native_context=128,
        attn_type="gqa",
        swa_layer_buckets=[(0, 2, 4096)],  # 2 层全覆盖
    )
    model = Transformer1B(cfg)
    groups = split_param_groups(model, weight_decay=0.1)
    assert len(groups) == 2
    # 所有 requires_grad 参数都进组
    all_group_ids = {id(p) for g in groups for p in g["params"]}
    all_model_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert all_group_ids == all_model_ids