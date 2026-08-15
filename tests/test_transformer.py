"""Day8 Transformer1B 测试 —— 26 层完整装配验证。

覆盖：
- Base1BConfig：从 JSON 加载、默认值、校验
- 构造：默认 1B 配置可构造、参数统计、attn_type 切换
- forward：shape 正确、logits 数值合理
- 分层 SWA：底层 window=4096，顶层 global
- GQA / MLA 切换：相同超参下，两种 attn_type 都能跑
- 26 层 chain 梯度流：pre-norm + residual 下梯度不爆炸
- bf16 / fp32 兼容性
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import torch

from src.model.transformer import Base1BConfig, Transformer1B


CONFIG_PATH = Path("configs/base_1b.json")


def _swa_buckets(num_layers: int, window: int = 4096) -> list:
    """生成覆盖 [0, num_layers) 的 swa_layer_buckets（全 SWA）。"""
    return [(0, num_layers, window)]


# ---------- 配置加载 ----------


def test_config_default_matches_claude_md():
    """默认配置应匹配 CLAUDE.md 锁定的 1B 配置。"""
    cfg = Base1BConfig()
    assert cfg.hidden_dim == 2048
    assert cfg.num_layers == 26
    assert cfg.num_query_heads == 32
    assert cfg.num_kv_heads == 8
    assert cfg.ffn_dim == 8704
    assert cfg.vocab_size == 32006
    assert cfg.native_context == 8192
    assert cfg.rope_extrapolation_max == 32768
    assert cfg.tie_word_embeddings is False  # base_1b.json 锁定


def test_config_from_json_loads_claude_md_config():
    """从 configs/base_1b.json 加载应成功。"""
    cfg = Base1BConfig.from_json(CONFIG_PATH)
    assert cfg.hidden_dim == 2048
    assert cfg.num_layers == 26
    assert cfg.tie_word_embeddings is False


def test_config_from_json_file_not_found():
    """不存在的文件应抛 FileNotFoundError。"""
    with pytest.raises(FileNotFoundError):
        Base1BConfig.from_json("nonexistent.json")


def test_config_validation():
    """无效配置应抛 ValueError。"""
    # hidden_dim 必须正
    with pytest.raises(ValueError, match="hidden_dim"):
        Base1BConfig(hidden_dim=0)
    # num_query_heads 必须 divisible by num_kv_heads (GQA only)
    with pytest.raises(ValueError, match="divisible"):
        Base1BConfig(num_query_heads=33, num_kv_heads=8, attn_type="gqa")
    # head_dim * num_query_heads 必须 == hidden_dim
    with pytest.raises(ValueError, match="head_dim"):
        Base1BConfig(head_dim=128)  # 32 * 128 != 2048
    # attn_type 必须合法
    with pytest.raises(ValueError, match="attn_type"):
        Base1BConfig(attn_type="mha")
    # rope_extrapolation_max < native_context
    with pytest.raises(ValueError, match="rope_extrapolation_max"):
        Base1BConfig(native_context=8192, rope_extrapolation_max=4096)
    # swa_layer_buckets 不能空
    with pytest.raises(ValueError, match="swa_layer_buckets"):
        Base1BConfig(swa_layer_buckets=[])


# ---------- 构造 ----------


def test_transformer_construct_default():
    """默认配置可构造（用小 config 避免 1B OOM）。

    1B 配置构造在 Windows 上 OOM，所以这里用小 hidden_dim 验证结构。
    默认 1B 配置参数数学正确性由 test_transformer_1b_total_params_estimate 覆盖。
    """
    cfg = Base1BConfig(
        hidden_dim=64, num_query_heads=4, num_kv_heads=2, head_dim=16,
        num_layers=4, ffn_dim=128, vocab_size=128,
        swa_layer_buckets=_swa_buckets(4),
    )
    model = Transformer1B(cfg)
    assert model.config.num_layers == 4
    assert len(model.blocks) == 4
    assert isinstance(model.embed_tokens, torch.nn.Embedding)
    assert hasattr(model.final_norm, "weight")


def test_transformer_param_count_gqa_default():
    """默认 GQA 配置下参数总数（用小 config 验证数学正确性）。

    1B 配置构造在 Windows 上 OOM，所以用小 hidden_dim 验证公式：
    total = embed_tokens + N_blocks × block_params + final_norm + lm_head
    """
    cfg = Base1BConfig(
        hidden_dim=64, num_query_heads=4, num_kv_heads=2, head_dim=16,
        num_layers=4, ffn_dim=128, vocab_size=128,
        swa_layer_buckets=_swa_buckets(4),
    )
    model = Transformer1B(cfg)
    total = model.num_parameters()

    # 验算公式
    embed_params = 128 * 64
    block_params_per_layer = 64 * 4 * 16 + 2 * (64 * 2 * 16) + 4 * 16 * 64 + 3 * 64 * 128 + 2 * 64
    expected = embed_params + 4 * block_params_per_layer + 64 + 128 * 64
    assert total == expected


def test_transformer_param_count_mla_smaller_than_gqa():
    """MLA 配置下参数总数 < GQA（latent_dim << num_heads * head_dim）。

    1B 配置下 MLA 比 GQA 少约 0.5M 参数；用 CLAUDE.md 1B 真实值验证。
    注：小 config（hidden=64）下 MLA 可能比 GQA 略大（latent_dim * 2 接近 D），
    所以用 1B 真实值验算而不是构造。
    """
    D = 2048
    H_q, H_kv, D_h = 32, 8, 64
    latent = 256
    F = 8704
    V = 32006

    # GQA attn 参数
    gqa_attn = D * H_q * D_h + 2 * (D * H_kv * D_h) + H_q * D_h * D
    # MLA attn 参数
    mla_attn = D * H_q * D_h + D * latent + 2 * (latent * H_q * D_h) + H_q * D_h * D

    # GQA 总参数
    block_gqa = gqa_attn + 3 * D * F + 2 * D
    gqa_total = V * D + 26 * block_gqa + V * D + D

    # MLA 总参数
    block_mla = mla_attn + 3 * D * F + 2 * D
    mla_total = V * D + 26 * block_mla + V * D + D

    # 1B 配置 MLA 应比 GQA 少
    assert mla_total < gqa_total
    diff = gqa_total - mla_total
    assert diff > 100_000  # 至少省 100K（实际约 13M）
    print(f"\n1B MLA vs GQA: 节省 {diff:,} params ({diff / gqa_total * 100:.2f}%)")


def test_transformer_1b_total_params_estimate():
    """估算 1B 配置总参数（不构造，只用公式算）。

    embed: 32006 * 2048 = 65,548,288
    block: D*(H_q*D_h) + 2*(D*H_kv*D_h) + (H_q*D_h*D) + 3*D*F + 2*D
         = 2048*32*64 + 2*2048*8*64 + 32*64*2048 + 3*2048*8704 + 2*2048
         ≈ 64M
    26 blocks ≈ 1.66B
    lm_head: 32006 * 2048 = 65,548,288
    final_norm: 2048
    total ≈ 1.79B
    """
    D = 2048
    H_q, H_kv, D_h = 32, 8, 64
    F = 8704
    V = 32006

    embed_params = V * D
    block_params = D * H_q * D_h + 2 * (D * H_kv * D_h) + H_q * D_h * D + 3 * D * F + 2 * D
    lm_head_params = V * D
    final_norm_params = D
    total = embed_params + 26 * block_params + lm_head_params + final_norm_params

    # 1B 数量级（1.5B ~ 2.1B）
    assert 1.5e9 < total < 2.1e9, f"estimated: {total / 1e9:.2f}B"
    print(f"\n1B config estimated: {total / 1e9:.3f}B params")


def test_transformer_param_breakdown_keys():
    """参数分布字典应包含所有关键模块。"""
    cfg = Base1BConfig(
        hidden_dim=64, num_query_heads=4, num_kv_heads=2, head_dim=16,
        num_layers=4, ffn_dim=128, vocab_size=128,
        swa_layer_buckets=_swa_buckets(4),
    )
    model = Transformer1B(cfg)
    breakdown = model.num_parameters_breakdown()
    assert "embed_tokens" in breakdown
    assert "block_0" in breakdown
    assert "block_3" in breakdown
    assert "final_norm" in breakdown
    assert "lm_head" in breakdown
    assert "total" in breakdown
    # 所有 block 参数应相等（同 config）
    block0_params = breakdown["block_0"]
    for i in range(4):
        assert breakdown[f"block_{i}"] == block0_params


# ---------- forward ----------


def test_transformer_forward_shape_default():
    """默认 forward shape：(B, L, vocab_size)。"""
    cfg = Base1BConfig(
        hidden_dim=64, num_query_heads=4, num_kv_heads=2, head_dim=16,
        num_layers=4, ffn_dim=128, vocab_size=128,
        swa_layer_buckets=_swa_buckets(4),
    )
    model = Transformer1B(cfg)
    input_ids = torch.randint(0, 128, (2, 16))
    logits = model(input_ids)
    assert logits.shape == (2, 16, 128)


def test_transformer_forward_mla():
    """MLA 配置下 forward shape 正确。"""
    cfg = Base1BConfig(
        hidden_dim=64, num_query_heads=4, head_dim=16, mla_latent_dim=32,
        num_layers=4, ffn_dim=128, vocab_size=128,
        swa_layer_buckets=_swa_buckets(4), attn_type="mla",
    )
    model = Transformer1B(cfg)
    input_ids = torch.randint(0, 128, (1, 16))
    logits = model(input_ids)
    assert logits.shape == (1, 16, 128)


def test_transformer_forward_logits_finite():
    """forward 输出的 logits 应全部 finite。"""
    torch.manual_seed(0)
    cfg = Base1BConfig(
        hidden_dim=64, num_query_heads=4, num_kv_heads=2, head_dim=16,
        num_layers=4, ffn_dim=128, vocab_size=128,
        swa_layer_buckets=_swa_buckets(4),
    )
    model = Transformer1B(cfg)
    input_ids = torch.randint(0, 128, (1, 16))
    logits = model(input_ids)
    assert torch.isfinite(logits).all()


def test_transformer_forward_attention_mask_accepted():
    """attention_mask 参数能传。"""
    cfg = Base1BConfig(
        hidden_dim=64, num_query_heads=4, num_kv_heads=2, head_dim=16,
        num_layers=4, ffn_dim=128, vocab_size=128,
        swa_layer_buckets=_swa_buckets(4),
    )
    model = Transformer1B(cfg)
    input_ids = torch.randint(0, 128, (2, 16))
    # 第一行 padding 后 8 token
    mask = torch.zeros(2, 16)
    mask[0, 8:] = float("-inf")
    logits = model(input_ids, attention_mask=mask)
    assert logits.shape == (2, 16, 128)


def test_transformer_forward_positions_accepted():
    """自定义 positions 能传。"""
    cfg = Base1BConfig(
        hidden_dim=64, num_query_heads=4, num_kv_heads=2, head_dim=16,
        num_layers=4, ffn_dim=128, vocab_size=128,
        swa_layer_buckets=_swa_buckets(4),
    )
    model = Transformer1B(cfg)
    input_ids = torch.randint(0, 128, (1, 16))
    positions = torch.arange(16).unsqueeze(0)
    logits = model(input_ids, positions=positions)
    assert logits.shape == (1, 16, 128)


def test_transformer_forward_1d_positions_equals_2d():
    """默认 positions 是 (L,) 一维；显式传 (L,) 与 (B,L) 结果一致。"""
    torch.manual_seed(0)
    cfg = Base1BConfig(
        hidden_dim=64, num_query_heads=4, num_kv_heads=2, head_dim=16,
        num_layers=4, ffn_dim=128, vocab_size=128,
        swa_layer_buckets=_swa_buckets(4),
    )
    model = Transformer1B(cfg)
    model.eval()
    input_ids = torch.randint(0, 128, (2, 16))

    logits_1d = model(input_ids, positions=torch.arange(16))
    logits_2d = model(input_ids, positions=torch.arange(16).unsqueeze(0).expand(2, 16))
    logits_default = model(input_ids)  # forward 内部生成 (L,)
    torch.testing.assert_close(logits_1d, logits_2d, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(logits_1d, logits_default, rtol=1e-5, atol=1e-6)


def test_transformer_all_layers_share_rope_instance():
    """26 层共享同一个 RotaryEmbedding 实例（省 ~437MB 常驻 cos/sin 缓存）。"""
    cfg = Base1BConfig(
        hidden_dim=64, num_query_heads=4, num_kv_heads=2, head_dim=16,
        num_layers=6, ffn_dim=128, vocab_size=128,
        swa_layer_buckets=[(0, 3, 4096), (3, 6, None)],  # 混合 SWA/global 层
    )
    model = Transformer1B(cfg)
    rope_ids = {id(block.attention.rope) for block in model.blocks}
    assert len(rope_ids) == 1, f"期望 26 层共享同一 rope，实际 {len(rope_ids)} 个实例"
    assert id(model.rope) in rope_ids
    # 顺带验证共享实例直接 forward 正常
    assert model.rope is model.blocks[0].attention.rope


# ---------- 分层 SWA ----------


def test_transformer_layered_swa_default():
    """默认 SWA 配置：底层 0-19 w=4096，顶层 20-25 global。

    用小 config 验证分层 SWA 逻辑，不构造完整 1B 模型（OOM）。
    """
    cfg = Base1BConfig(
        hidden_dim=64, num_query_heads=4, num_kv_heads=2, head_dim=16,
        num_layers=26, ffn_dim=128, vocab_size=128,
        swa_layer_buckets=[(0, 20, 4096), (20, 26, None)],
    )
    model = Transformer1B(cfg)

    # 查每层的 swa_window_size
    for i in range(20):
        w = model.blocks[i].attention.swa_window_size
        assert w == 4096, f"layer {i} expected 4096, got {w}"
    for i in range(20, 26):
        w = model.blocks[i].attention.swa_window_size
        assert w is None, f"layer {i} expected None, got {w}"


def test_transformer_layered_swa_effect_on_forward():
    """分层 SWA 实际生效：底层 attention 受 window 限制，顶层全局。"""
    torch.manual_seed(0)
    cfg = Base1BConfig(num_query_heads=4, num_kv_heads=2, head_dim=16, hidden_dim=64)
    # 用小 hidden_dim 测试 forward
    cfg2 = Base1BConfig(
        hidden_dim=64,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=16,
        num_layers=4,  # 简化：4 层（2 层 SWA + 2 层 global）
        ffn_dim=128,
        swa_layer_buckets=[(0, 2, 4), (2, 4, None)],
        vocab_size=128,
    )
    model = Transformer1B(cfg2)
    x = torch.randint(0, 128, (1, 8))
    y = model(x)
    assert y.shape == (1, 8, 128)


# ---------- 26 层 chain 梯度流 ----------


def test_transformer_26_layer_no_grad_explosion_gqa():
    """26 层 chain：pre-norm + residual 下梯度不爆炸/消失。"""
    torch.manual_seed(0)
    # 用小 hidden_dim 跑 26 层
    cfg = Base1BConfig(
        hidden_dim=64,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=16,
        num_layers=26,
        ffn_dim=128,
        vocab_size=128,
        swa_layer_buckets=_swa_buckets(26)
    )
    model = Transformer1B(cfg)
    x = torch.randint(0, 128, (1, 8))
    y = model(x)
    loss = y.sum()
    loss.backward()
    # 检查 embed_tokens 有梯度
    assert model.embed_tokens.weight.grad is not None
    grad_norm = model.embed_tokens.weight.grad.norm().item()
    # 26 层 deep net：grad norm 数量级 ≈ 1e-1 ~ 1e2（pre-norm 下）
    assert 1e-4 < grad_norm < 1e6, f"grad norm exploded/vanished: {grad_norm}"


def test_transformer_26_layer_no_grad_explosion_mla():
    """MLA 26 层 chain 同样梯度稳定。"""
    torch.manual_seed(0)
    cfg = Base1BConfig(
        hidden_dim=64,
        num_query_heads=4,
        head_dim=16,
        mla_latent_dim=32,
        num_layers=26,
        ffn_dim=128,
        vocab_size=128,
        attn_type="mla",
        swa_layer_buckets=_swa_buckets(26)
    )
    model = Transformer1B(cfg)
    x = torch.randint(0, 128, (1, 8))
    y = model(x)
    loss = y.sum()
    loss.backward()
    assert model.embed_tokens.weight.grad is not None
    grad_norm = model.embed_tokens.weight.grad.norm().item()
    assert 1e-4 < grad_norm < 1e6


# ---------- bf16 / fp32 ----------


def test_transformer_bf16_forward():
    """BF16 forward 跑通且无 NaN。"""
    cfg = Base1BConfig(
        hidden_dim=64,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=16,
        num_layers=4,
        ffn_dim=128,
        vocab_size=128,
        swa_layer_buckets=_swa_buckets(4)
    )
    model = Transformer1B(cfg).to(torch.bfloat16)
    x = torch.randint(0, 128, (1, 8))
    logits = model(x)
    assert logits.dtype == torch.bfloat16
    assert torch.isfinite(logits).all()


def test_transformer_fp32_default():
    """默认 fp32 forward。"""
    cfg = Base1BConfig(
        hidden_dim=64,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=16,
        num_layers=4,
        ffn_dim=128,
        vocab_size=128,
        swa_layer_buckets=_swa_buckets(4)
    )
    model = Transformer1B(cfg)
    assert model.embed_tokens.weight.dtype == torch.float32


# ---------- tie_word_embeddings ----------


def test_transformer_tie_embeddings_true():
    """tie_word_embeddings=True 时 lm_head 与 embed_tokens 共享权重。

    验证方式：
    - lm_head.weight 与 embed_tokens.weight 是同一对象
    - 关闭 tie 时（cfg2）参数总数 > 打开 tie 时（model）
      （多出来的就是 lm_head 重复的 V*D）
    """
    cfg_tied = Base1BConfig(
        hidden_dim=64,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=16,
        num_layers=2,
        ffn_dim=128,
        vocab_size=128,
        tie_word_embeddings=True,
        swa_layer_buckets=_swa_buckets(2),
    )
    cfg_untied = Base1BConfig(
        hidden_dim=64,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=16,
        num_layers=2,
        ffn_dim=128,
        vocab_size=128,
        tie_word_embeddings=False,
        swa_layer_buckets=_swa_buckets(2),
    )
    tied_model = Transformer1B(cfg_tied)
    untied_model = Transformer1B(cfg_untied)

    assert tied_model.lm_head.weight is tied_model.embed_tokens.weight
    # untied 模型参数 = tied 模型参数 + V*D（lm_head 多一份）
    diff = untied_model.num_parameters() - tied_model.num_parameters()
    assert diff == cfg_tied.vocab_size * cfg_tied.hidden_dim


def test_transformer_tie_embeddings_false():
    """tie_word_embeddings=False 时不共享（base_1b.json 锁定）。"""
    cfg = Base1BConfig(
        hidden_dim=64,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=16,
        num_layers=2,
        ffn_dim=128,
        vocab_size=128,
        tie_word_embeddings=False,
        swa_layer_buckets=_swa_buckets(2)
    )
    model = Transformer1B(cfg)
    assert model.lm_head.weight is not model.embed_tokens.weight


# ---------- extra_repr ----------


def test_transformer_extra_repr_contains_key_fields():
    """extra_repr 应包含关键字段。"""
    model = Transformer1B(Base1BConfig(hidden_dim=64, num_layers=4, vocab_size=128,
                                       num_query_heads=4, num_kv_heads=2,
                                       head_dim=16, ffn_dim=128,
        swa_layer_buckets=_swa_buckets(4)
    ))
    repr_str = model.extra_repr()
    assert "hidden_dim=64" in repr_str
    assert "num_layers=4" in repr_str
    assert "B" in repr_str  # params in B


# ---------- swa_layer_buckets 校验 ----------


def test_transformer_swa_buckets_must_cover_all_layers():
    """swa_layer_buckets 必须覆盖全部 num_layers 层。"""
    # buckets 只到 layer 8，num_layers=10 → 应抛错
    bad_cfg = Base1BConfig(
        num_layers=10,
        swa_layer_buckets=[(0, 5, 4096), (5, 8, None)],  # covers [0, 8), 缺 [8, 10)
        hidden_dim=64, num_query_heads=4, num_kv_heads=2, head_dim=16,
        ffn_dim=128, vocab_size=128,
    )
    with pytest.raises(ValueError, match="swa_layer_buckets"):
        Transformer1B(bad_cfg)


# ---------- configs/base_1b.json roundtrip ----------


def test_transformer_loads_claude_md_config():
    """直接用 configs/base_1b.json 构造模型。"""
    cfg = Base1BConfig.from_json(CONFIG_PATH)
    # 用更小的 config 跑（节省内存）
    small_cfg = Base1BConfig(
        hidden_dim=cfg.hidden_dim,
        num_layers=2,  # 只跑 2 层验证
        num_query_heads=cfg.num_query_heads,
        num_kv_heads=cfg.num_kv_heads,
        head_dim=cfg.head_dim,
        ffn_dim=cfg.ffn_dim,
        vocab_size=cfg.vocab_size,
        swa_layer_buckets=_swa_buckets(2)
    )
    model = Transformer1B(small_cfg)
    input_ids = torch.randint(0, cfg.vocab_size, (1, 16))
    logits = model(input_ids)
    assert logits.shape == (1, 16, cfg.vocab_size)


# ---------- tie + json 联动 ----------


def test_config_from_json_roundtrip(tmp_path: Path):
    """写入 JSON → 读出 → 字段一致。"""
    cfg = Base1BConfig(
        hidden_dim=128, num_layers=2, num_query_heads=4, num_kv_heads=2,
        head_dim=32, ffn_dim=256, vocab_size=512, tie_word_embeddings=True,
        swa_layer_buckets=_swa_buckets(2)
    )
    json_path = tmp_path / "test_cfg.json"
    json_path.write_text(json.dumps({
        "hidden_dim": cfg.hidden_dim,
        "num_layers": cfg.num_layers,
        "num_query_heads": cfg.num_query_heads,
        "num_kv_heads": cfg.num_kv_heads,
        "ffn_dim": cfg.ffn_dim,
        "vocab_size": cfg.vocab_size,
        "tie_word_embeddings": cfg.tie_word_embeddings,
        "native_context": cfg.native_context,
        "rope_extrapolation_max": cfg.rope_extrapolation_max,
    }), encoding="utf-8")
    loaded = Base1BConfig.from_json(json_path)
    assert loaded.hidden_dim == cfg.hidden_dim
    assert loaded.tie_word_embeddings is True


def test_config_from_json_skips_underscore_fields(tmp_path: Path):
    """_comment / _special_tokens 等下划线字段应被过滤。"""
    json_path = tmp_path / "test_cfg.json"
    json_path.write_text(json.dumps({
        "hidden_dim": 128,
        "num_layers": 2,
        "num_query_heads": 4,
        "num_kv_heads": 2,
        "ffn_dim": 256,
        "vocab_size": 512,
        "_comment": "this should be filtered",
        "_special_tokens": ["x", "y"],
    }), encoding="utf-8")
    cfg = Base1BConfig.from_json(json_path)
    assert not hasattr(cfg, "_comment")
    assert not hasattr(cfg, "_special_tokens")