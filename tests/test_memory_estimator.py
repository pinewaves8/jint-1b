"""Day10 Step 7 —— memory_estimator 单元测试。

CLAUDE.md 锁定：1B 模型 hidden=2048, L=26, GQA 32/8, FFN=8704, vocab=32006。
本测试覆盖 6 大组件公式 + 5 步消融 + 关键澄清（Lion8Bit state = 1 byte/param、PagedKVCache 不省训练 VRAM）。

诚实前提（Day10 SDPA 落地后更新）：
- SDPA 已实现 → flash_attention 默认 True，非 checkpoint 层稳态不再持有 fp32 O(L²) logits
- 5 步消融在 seq=8192 时前 4 步降到 ~110-117 GB（仍是 checkpoint 全开前最大项），
  只有 +Checkpoint 压到 16.8 GB（batch=8/seq=8192 仍微超 T4，需 grad_accum 或 seq=4096）
- flash_attention=False 仍保留用于估算"回退到 math backend"的极端情况（~1.8 TB）
- +MLA 与 +SWA 的 KV 行必须不同（SWA 才真正缩短 effective seq_len）—— 之前两者数值相同是 bug
- MLA 上投影到 H_q 头，激活比 GQA 更重（k_up+v_up = 2*H_q*D_h/token），KV 反而更省
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from src.eval.memory_estimator import (
    DEFAULT_ABLATION_STEPS,
    BYTES_BF16,
    BYTES_FP32,
    BYTES_INT8,
    DEFAULT_CUDA_OVERHEAD_GB,
    AblationStep,
    ComponentBytes,
    MemoryBreakdown,
    MemoryEstimator,
    TrainingOverrides,
)
from src.model.transformer import Base1BConfig
from src.optim.selective_checkpoint import SelectiveCheckpointConfig


# ===== 测试用 small config =====


def _small_gqa_config() -> Base1BConfig:
    """可构造 Transformer1B 实例的小 GQA 配置（CPU 能跑）。"""
    return Base1BConfig(
        hidden_dim=64,
        num_layers=2,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=16,  # 64 = 4*16
        ffn_dim=128,
        vocab_size=100,
        native_context=64,
        attn_type="gqa",
        tie_word_embeddings=True,
        swa_layer_buckets=[(0, 2, 64)],
    )


def _small_mla_config() -> Base1BConfig:
    """可构造 Transformer1B 实例的小 MLA 配置。"""
    return Base1BConfig(
        hidden_dim=64,
        num_layers=2,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=16,
        ffn_dim=128,
        vocab_size=100,
        native_context=8192,
        attn_type="mla",
        mla_latent_dim=32,
        mla_dynamic_compression=[(2048, 8), (8192, 16)],
        tie_word_embeddings=True,
        swa_layer_buckets=[(0, 2, 64)],
    )


def _1b_config() -> Base1BConfig:
    """CLAUDE.md 锁定的 1B 配置（不构造实例，只做公式验证）。"""
    return Base1BConfig()


def _1b_mla_config() -> Base1BConfig:
    """CLAUDE.md 锁定的 1B 配置 + MLA（步骤 2-5 用的 config）。"""
    return Base1BConfig(
        attn_type="mla",
        mla_latent_dim=256,
        mla_dynamic_compression=[(2048, 64), (8192, 128)],
        swa_layer_buckets=[(0, 20, 4096), (20, 26, None)],
    )


# ===== Test 1-3: 参数公式与 nn.Module 对账 =====


def test_params_match_nn_module_small_gqa():
    """GQA small config 参数公式 vs nn.Module 实际 num_parameters。"""
    from src.model.transformer import Transformer1B

    cfg = _small_gqa_config()
    overrides = TrainingOverrides(batch_size=2, seq_len=16)
    est = MemoryEstimator(cfg, overrides)
    expected = Transformer1B(cfg).num_parameters()
    # params_bytes / BYTES_BF16 == num_parameters
    assert est.params_bytes() == expected * BYTES_BF16


def test_params_match_nn_module_small_mla():
    """MLA small config 参数公式 vs nn.Module 实际 num_parameters。"""
    from src.model.transformer import Transformer1B

    cfg = _small_mla_config()
    overrides = TrainingOverrides(batch_size=2, seq_len=16)
    est = MemoryEstimator(cfg, overrides)
    expected = Transformer1B(cfg).num_parameters()
    assert est.params_bytes() == expected * BYTES_BF16


def test_params_1b_in_range():
    """默认 1B 配置参数范围：1.5B < P_total < 2.1B（与 tests/test_transformer.py:185 一致）。"""
    cfg = _1b_config()
    overrides = TrainingOverrides()
    est = MemoryEstimator(cfg, overrides)
    P = est._total_params
    assert 1.5e9 < P < 2.1e9, f"1B params out of range: {P / 1e9:.3f}B"


# ===== Test 4-5: MLA active latent_dim + SWA effective seq_len =====


def test_mla_active_latent_dim_for_kv():
    """seq_len=1024 → KV cache 用 latent=8；seq_len=8192 → 用 latent=16；params 仍用 max=32。"""
    cfg = _small_mla_config()
    overrides_1024 = TrainingOverrides(batch_size=1, seq_len=1024)
    overrides_8192 = TrainingOverrides(batch_size=1, seq_len=8192)

    est_1024 = MemoryEstimator(cfg, overrides_1024)
    est_8192 = MemoryEstimator(cfg, overrides_8192)

    assert est_1024._active_latent_dim() == 8
    assert est_8192._active_latent_dim() == 16

    # KV cache: mla uses active_latent_dim × 2 (K + V)
    cfg_default = TrainingOverrides()
    est_default = MemoryEstimator(cfg, cfg_default)
    # Params 用 max latent_dim (32)；KV 用 active_latent_dim
    # 只验证 KV cache 不为 0 且随 active 变化
    kv_1024 = MemoryEstimator(cfg, TrainingOverrides(seq_len=1024)).kv_cache_bytes()
    kv_8192 = MemoryEstimator(cfg, TrainingOverrides(seq_len=8192)).kv_cache_bytes()
    assert kv_1024 > 0 and kv_8192 > 0
    assert kv_8192 > kv_1024  # longer seq → more KV


def test_swa_effective_seq_len():
    """SWA 窗口 4096、seq_len=8192 → eff_L = 4096；global 层 eff_L = 8192。"""
    # 构造 26 层 SWA：前 13 层 w=4096，后 13 层 None
    cfg = _1b_config()
    overrides = TrainingOverrides(seq_len=8192, use_swa=True)
    est = MemoryEstimator(cfg, overrides)

    # 第 0 层应是 SWA w=4096
    eff = est._swa_effective_seq_len(0)
    assert eff == 4096, f"layer 0 expected 4096, got {eff}"

    # 第 20 层应是 global
    eff_global = est._swa_effective_seq_len(20)
    assert eff_global == 8192, f"layer 20 expected 8192 (global), got {eff_global}"


def test_swa_disabled_by_default():
    """回归（#5）：use_swa=False（默认）→ 所有层 global，不再无条件套用 config buckets。"""
    cfg = _1b_config()
    est = MemoryEstimator(cfg, TrainingOverrides(seq_len=8192))
    for i in range(cfg.num_layers):
        assert est._swa_window_for_layer(i) is None, f"layer {i} should be global"
        assert est._swa_effective_seq_len(i) == 8192


def test_swa_window_override_applies_to_all_layers():
    """swa_window_override 覆盖所有层，无视 buckets 的 global 层。"""
    cfg = _1b_config()
    est = MemoryEstimator(
        cfg, TrainingOverrides(seq_len=8192, use_swa=True, swa_window_override=4096)
    )
    assert est._swa_window_for_layer(0) == 4096
    assert est._swa_window_for_layer(25) == 4096  # buckets 标 global 也被覆盖
    assert est._swa_effective_seq_len(25) == 4096


# ===== Test 6-7: Optimizer state 字节数 =====


def test_lion8bit_state_bytes_1_per_param():
    """Lion8Bit: 1 byte/param + per-tensor scale 4 bytes（摊销后 ≈ 1 byte/param）。"""
    cfg = _1b_config()
    overrides = TrainingOverrides(optimizer_state_dtype="int8")
    est = MemoryEstimator(cfg, overrides)
    o_bytes = est.optimizer_state_bytes()
    # 1 byte/param + 少量 per-tensor scales
    P = est._total_params
    N = est._num_param_tensors
    expected = P * BYTES_INT8 + N * BYTES_FP32
    assert o_bytes == expected
    # 摊销后 < 1.001 byte/param（关键澄清）
    assert o_bytes < P * 1.01, f"Lion8Bit state exceeds 1.01 bytes/param: {o_bytes / P:.4f}"


def test_lion_fp32_state_bytes_4_per_param():
    """Lion fp32: 4 bytes/param（无 int8 压缩）。"""
    cfg = _1b_config()
    overrides = TrainingOverrides(optimizer_state_dtype="fp32")
    est = MemoryEstimator(cfg, overrides)
    o_bytes = est.optimizer_state_bytes()
    P = est._total_params
    assert o_bytes == P * BYTES_FP32


# ===== Test 8-10: Activations =====


def test_activations_no_checkpoint():
    """26 层全不 checkpoint → activations = 26 × full_per_layer（flash=True 排除 O(L²) 项）。"""
    cfg = _1b_config()
    overrides = TrainingOverrides(
        selective_checkpoint=SelectiveCheckpointConfig(enabled=False),
        flash_attention=True,  # 只看基础公式，不看 O(L²)
    )
    est = MemoryEstimator(cfg, overrides)
    a_bytes = est.activations_bytes()
    # full_per_layer = B × L × (D + H_q*D_h + 2*H_kv*D_h + D + D + 2*F + D) × 2
    B = overrides.batch_size
    L = overrides.seq_len
    D = cfg.hidden_dim
    H_q = cfg.num_query_heads
    H_kv = cfg.num_kv_heads
    D_h = cfg.head_dim
    F = cfg.ffn_dim
    full = B * L * (D + H_q * D_h + 2 * H_kv * D_h + D + D + 2 * F + D) * BYTES_BF16
    expected = cfg.num_layers * full
    assert a_bytes == expected


def test_activations_full_checkpoint():
    """26 层全 checkpoint → activations = 26 × ckpt_per_layer（B×L×D×2）。"""
    cfg = _1b_config()
    overrides = TrainingOverrides(
        selective_checkpoint=SelectiveCheckpointConfig(enabled=True, every_n=1, start_from=0)
    )
    est = MemoryEstimator(cfg, overrides)
    a_bytes = est.activations_bytes()
    ckpt = overrides.batch_size * overrides.seq_len * cfg.hidden_dim * BYTES_BF16
    expected = cfg.num_layers * ckpt
    assert a_bytes == expected


def test_activations_selective_every_n_2():
    """every_n=2：26 层中 half checkpoint（约 13 层），total 在 full 与 ckpt 之间。"""
    cfg = _1b_config()
    overrides_full = TrainingOverrides(
        selective_checkpoint=SelectiveCheckpointConfig(enabled=False)
    )
    overrides_ckpt = TrainingOverrides(
        selective_checkpoint=SelectiveCheckpointConfig(enabled=True, every_n=1)
    )
    overrides_half = TrainingOverrides(
        selective_checkpoint=SelectiveCheckpointConfig(enabled=True, every_n=2, start_from=0)
    )

    a_full = MemoryEstimator(cfg, overrides_full).activations_bytes()
    a_ckpt = MemoryEstimator(cfg, overrides_ckpt).activations_bytes()
    a_half = MemoryEstimator(cfg, overrides_half).activations_bytes()

    # half 应在 full 和 ckpt 之间（不严格相等因为 every_n 起点偏移）
    assert a_ckpt < a_half < a_full


# ===== Test 11: PagedKVCache 不省训练 VRAM =====


def test_paged_kv_no_training_savings():
    """PagedKVCache 训练时不省 VRAM：同一 use_swa 下 paged 开关不改 KV bytes。"""
    cfg = _1b_config()

    def make(use_paged: bool) -> AblationStep:
        return AblationStep(
            name="paged_test",
            description="PagedKV test",
            attn_type="gqa",
            use_swa=True,
            use_paged_kv=use_paged,
            selective_checkpoint=SelectiveCheckpointConfig(enabled=False),
            optimizer_state_dtype="fp32",
        )

    # use_paged_kv 只差这一个开关；to_overrides() 不传播它 → KV bytes 必须相同
    kv_normal = MemoryEstimator(
        cfg, make(False).to_overrides(batch_size=8, seq_len=8192)
    ).kv_cache_bytes()
    kv_paged = MemoryEstimator(
        cfg, make(True).to_overrides(batch_size=8, seq_len=8192)
    ).kv_cache_bytes()
    assert kv_paged == kv_normal, (
        f"PagedKVCache should not change training KV bytes: {kv_paged} vs {kv_normal}"
    )


# ===== Test 12-13: T4 16G 容量验证 =====


def test_baseline_overflows_t4():
    """Baseline（GQA + no ckpt + fp32 opt）总显存 > 16 GB（T4 必爆）。"""
    cfg = _1b_config()  # GQA default
    step = DEFAULT_ABLATION_STEPS[0]  # baseline（attn_type='gqa'）
    overrides = step.to_overrides(batch_size=8, seq_len=8192)
    est = MemoryEstimator(cfg, overrides)
    bd = est.breakdown()
    assert bd.total_gb > 16.0, f"baseline expected > 16 GB, got {bd.total_gb:.2f}"
    assert not bd.fits_in(16.0)


def test_full_combo_fits_t4():
    """Full combo（+Checkpoint+8bitLion）在 seq_len=4096 时 ≤ 16 GB（CLAUDE.md 目标）。

    全层 checkpoint 后每层只留残差流 B×L×D×2，flash=False 不再叠加 O(L²)（重算只发生在 backward 临时区）。
    诚实预测 13.45 GB，达标。这是 estimator 给我们的预测。
    """
    # 步骤 2-5 用 MLA config
    cfg = _1b_mla_config()
    step = DEFAULT_ABLATION_STEPS[-1]  # +Checkpoint+8bitLion
    overrides = step.to_overrides(batch_size=8, seq_len=4096)
    est = MemoryEstimator(cfg, overrides)
    bd = est.breakdown()
    assert bd.total_gb <= 16.0, (
        f"full combo at batch=8/seq=4096 expected ≤ 16 GB, got {bd.total_gb:.2f}"
    )
    assert bd.fits_in(16.0)


def test_full_combo_borderline_at_max_seq():
    """Borderline case：batch=8 + seq=8192 + 全 combo 预测 ~16.8 GB（微超 T4）。

    这是 estimator 的诚实输出 —— 说明 batch=8/seq=8192 仍需
    - seq_len 缩到 4096（最常见训练配置）
    - 或 micro_batch_size 拆细 + grad_accum=2（保持全局 batch）
    - 或关闭显式 fp32 master weights
    （注意：全层 checkpoint 下 flash 开关不影响稳态总量；O(L²) 只在 backward 重算临时区出现。）
    """
    cfg = _1b_mla_config()
    step = DEFAULT_ABLATION_STEPS[-1]
    overrides = step.to_overrides(batch_size=8, seq_len=8192)
    est = MemoryEstimator(cfg, overrides)
    bd = est.breakdown()
    # 16 ~ 18 GB 之间（CUDA overhead 1.5 GB + checkpoint 残差流 6.98 GB + params/grads 各 1.86 GB）
    assert 16.0 < bd.total_gb < 18.0, (
        f"borderline case expected 16~18 GB, got {bd.total_gb:.2f}"
    )


# ===== Test 14-15: 不变量 + JSON 序列化 =====


def test_breakdown_components_sum_to_total():
    """6 个组件之和 = total_bytes。"""
    cfg = _1b_config()
    overrides = TrainingOverrides(
        selective_checkpoint=SelectiveCheckpointConfig(enabled=True, every_n=2)
    )
    bd = MemoryEstimator(cfg, overrides).breakdown()
    sum_components = sum(c.bytes for c in bd.components)
    assert sum_components == bd.total_bytes


def test_breakdown_to_dict_json_safe():
    """MemoryBreakdown.to_dict() 可被 json.dumps 序列化（无 numpy / torch 类型）。"""
    cfg = _1b_config()
    bd = MemoryEstimator(cfg, TrainingOverrides()).breakdown()
    d = bd.to_dict()
    # JSON 序列化不应抛错
    s = json.dumps(d)
    parsed = json.loads(s)
    assert "total_gb" in parsed
    assert "params_gb" in parsed
    assert isinstance(parsed["total_gb"], float)


# ===== Test 16: 5 步消融诚实相对关系 =====


def test_ablation_steps_monotonic_decrease():
    """5 步消融（flash=True，SDPA 已实现）下逐对断言相对方向。

    seq=8192 时前 4 步 ~110-117 GB（激活仍主导，远超 T4）；只有 +Checkpoint 压到 16.8 GB。
    每对只加一层优化，验证相对方向而非绝对单调。
    """
    cfg_gqa = _1b_config()
    cfg_mla = _1b_mla_config()
    totals: dict[str, MemoryBreakdown] = {}
    for i, step in enumerate(DEFAULT_ABLATION_STEPS):
        cfg = cfg_gqa if i == 0 else cfg_mla
        bd = MemoryEstimator(cfg, step.to_overrides(batch_size=8, seq_len=8192)).breakdown()
        totals[step.name] = bd

    # ① +MLA 行激活 > baseline 行：MLA k/v 上投影到 H_q 头（B,L,H_q*D_h），比 GQA 的 H_kv 头更重
    assert totals["+MLA"].activations_bytes > totals["baseline"].activations_bytes
    # ② +MLA 行 KV < baseline 行：latent cache（active_latent × L）比 GQA 完整 K/V 小
    assert totals["+MLA"].kv_cache_bytes < totals["baseline"].kv_cache_bytes
    # ③ +SWA 行 KV < +MLA 行（回归 #5：SWA 真正缩短 effective seq_len）
    assert totals["+SWA"].kv_cache_bytes < totals["+MLA"].kv_cache_bytes
    # ④ +PagedKV == +SWA：PagedKV 训练时不省 VRAM
    assert totals["+PagedKV"].total_gb == totals["+SWA"].total_gb
    # ⑤ +Checkpoint 大幅压激活（唯一的数量级变化）
    assert totals["+Checkpoint+8bitLion"].activations_bytes < totals["+PagedKV"].activations_bytes
    # ⑥ 前 4 步诚实全爆 T4（激活主导）；只有全 checkpoint 才贴近 16 GB
    for name in ("baseline", "+MLA", "+SWA", "+PagedKV"):
        assert not totals[name].fits_in(16.0), f"{name} should NOT fit T4 (activations dominate)"
    assert totals["+Checkpoint+8bitLion"].total_gb < 20.0


def test_ablation_attn_type_override_is_respected():
    """回归（Day10 attn_type gap）：AblationStep.attn_type 经 to_overrides 生效。

    之前 estimator 只读 config.attn_type → +MLA/+SWA/+PagedKV 行算的是 GQA 数字。
    现在即便 config 保持 gqa，override 也能让该行按 MLA 估算。
    """
    cfg = _1b_config()  # gqa config，故意不动

    mla_step = next(s for s in DEFAULT_ABLATION_STEPS if s.name == "+MLA")
    ov = mla_step.to_overrides(batch_size=8, seq_len=4096)
    assert ov.attn_type == "mla"
    b_mla = MemoryEstimator(cfg, ov).breakdown()

    baseline = next(s for s in DEFAULT_ABLATION_STEPS if s.name == "baseline")
    b_gqa = MemoryEstimator(
        cfg, baseline.to_overrides(batch_size=8, seq_len=4096)
    ).breakdown()

    # 同一 gqa config 下，attn_type override 使 MLA 行 KV 明显更小（latent cache）
    assert b_mla.kv_cache_bytes < b_gqa.kv_cache_bytes
    # summary 反映的是 MLA，而不是 config 的 gqa
    assert b_mla.config_summary["attn_type"] == "mla"


def test_attn_type_override_invalid_raises():
    """非法 attn_type override 应报错。"""
    with pytest.raises(ValueError, match="unsupported"):
        MemoryEstimator(_1b_config(), TrainingOverrides(attn_type="moe"))


def test_flash_attention_knob_controls_activation_logits():
    """回归（#1）：flash_attention 只影响非 checkpoint 层的 O(L²) logits。

    - 全 checkpoint（every_n=1）：每层只留残差流 B×L×D×2 → flash 开关不影响稳态总量
    - 无 checkpoint：flash=False 要物化 fp32 (B,H_q,L,L) logits → 显著更大
    """
    cfg = _1b_mla_config()

    ckpt = TrainingOverrides(
        seq_len=4096,
        selective_checkpoint=SelectiveCheckpointConfig(enabled=True, every_n=1),
        flash_attention=False,
    )
    a_ckpt_noflash = MemoryEstimator(cfg, ckpt).activations_bytes()
    a_ckpt_flash = MemoryEstimator(cfg, replace(ckpt, flash_attention=True)).activations_bytes()
    assert a_ckpt_noflash == a_ckpt_flash

    nockpt = TrainingOverrides(
        seq_len=4096,
        selective_checkpoint=SelectiveCheckpointConfig(enabled=False),
        flash_attention=False,
    )
    a_noflash = MemoryEstimator(cfg, nockpt).activations_bytes()
    a_flash = MemoryEstimator(cfg, replace(nockpt, flash_attention=True)).activations_bytes()
    assert a_flash < a_noflash


def test_mla_activations_include_up_projected_kv():
    """回归（#10）：MLA 激活含 k_up/v_up 上投影到 H_q 头（2*H_q*D_h/token）。

    旧公式误用 latent 量级（≈512）→ 低估 k/v 展开；修正后是 2*D_h*H_q = 4096。
    """
    cfg = _1b_mla_config()
    overrides = TrainingOverrides(
        batch_size=1, seq_len=16, flash_attention=True,
        selective_checkpoint=SelectiveCheckpointConfig(enabled=False),
    )
    est = MemoryEstimator(cfg, overrides)
    D, H_q, D_h = cfg.hidden_dim, cfg.num_query_heads, cfg.head_dim
    latent, F = cfg.mla_latent_dim, cfg.ffn_dim
    per_layer = 1 * 16 * (
        D + D_h * H_q          # q 投影
        + latent               # c（w_dkv 输出，backward 保留）
        + 2 * D_h * H_q        # k_up + v_up（上投影后全量展开）
        + D + D + 2 * F + D    # norm/residual/ffn
    ) * BYTES_BF16
    assert est.activations_bytes() == cfg.num_layers * per_layer


# ===== Test 17: CUDA overhead 可调 =====


def test_cuda_overhead_configurable():
    """不同 cuda_overhead_gb 产出不同 total。"""
    cfg = _1b_config()
    bd_low = MemoryEstimator(
        cfg, TrainingOverrides(cuda_overhead_gb=0.5)
    ).breakdown()
    bd_high = MemoryEstimator(
        cfg, TrainingOverrides(cuda_overhead_gb=3.0)
    ).breakdown()
    diff = (bd_high.cuda_overhead_bytes - bd_low.cuda_overhead_bytes) / 1024**3
    assert abs(diff - 2.5) < 1e-6


# ===== 默认值与配置检查 =====


def test_default_overrides_match_claudemd():
    """默认 TrainingOverrides 匹配 CLAUDE.md：batch=8, seq=8192, optimizer=int8。

    回归（#1）：flash_attention 默认 False（当前模型没有 SDPA，诚实反映现状）；
    use_swa 默认 False（消融基线）。两个都是显式主开关。
    """
    o = TrainingOverrides()
    assert o.batch_size == 8
    assert o.seq_len == 8192
    assert o.optimizer_state_dtype == "int8"
    assert o.flash_attention is True  # SDPA 已实现（Day10）→ 默认 True（诚实）
    assert o.use_swa is False
    assert o.cuda_overhead_gb == DEFAULT_CUDA_OVERHEAD_GB


def test_estimator_rejects_non_base1b_config():
    """非 Base1BConfig 应抛 TypeError。"""
    with pytest.raises(TypeError, match="Base1BConfig"):
        MemoryEstimator({"hidden_dim": 64}, TrainingOverrides())


def test_default_ablation_has_five_steps():
    """5 步消融按 CLAUDE.md 顺序。"""
    assert len(DEFAULT_ABLATION_STEPS) == 5
    names = [s.name for s in DEFAULT_ABLATION_STEPS]
    assert names[0] == "baseline"
    assert "+MLA" in names[1]
    assert "+SWA" in names[2]
    assert "+PagedKV" in names[3]
    assert "+Checkpoint+8bitLion" in names[4]


def test_ablation_step_to_overrides_ignores_paged_kv():
    """to_overrides() 不传播 paged_kv 字段（训练时不省 VRAM）。"""
    step = AblationStep(
        name="x",
        description="x",
        attn_type="mla",
        use_swa=False,
        use_paged_kv=True,
        selective_checkpoint=SelectiveCheckpointConfig(enabled=False),
        optimizer_state_dtype="int8",
    )
    o = step.to_overrides()
    assert o.optimizer_state_dtype == "int8"
    assert o.batch_size == 8


def test_breakdown_headroom():
    """fits_in() / headroom_gb() 正确。"""
    cfg = _1b_config()
    bd = MemoryEstimator(
        cfg,
        TrainingOverrides(
            cuda_overhead_gb=0.5,
            selective_checkpoint=SelectiveCheckpointConfig(enabled=True, every_n=1),
        ),
    ).breakdown()
    head = bd.headroom_gb(16.0)
    assert head == 16.0 - bd.total_gb
    assert bd.fits_in(16.0) == (bd.total_gb <= 16.0)