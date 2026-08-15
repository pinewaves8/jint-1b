"""Day10 显存估算器 —— 公式化预测 1B Transformer 训练显存。

CLAUDE.md Day10 任务：「显存优化消融对照」—— 在切到 Colab T4 实测前，
先用纯 Python 公式预测 5 步消融的 VRAM 占用。

## 6 大组件公式 + 来源

| 组件 | 公式 | 来源 |
|---|---|---|
| Params | `P_params × BYTES_BF16` | src/model/transformer.py:381-397 + tests/test_transformer.py:161-186 |
| Grads | `P_params × BYTES_BF16`（同参数量） | autograd 约定 |
| Optimizer state | Lion8Bit `≈ P_params × 1` / Lion fp32 `P_params × 4` | src/optim/lion_8bit.py:153-160 |
| Activations | sum over layers × (checkpointed or full) × B × L × bytes | src/optim/selective_checkpoint.py |
| KV cache | sum over layers: `2 × k × eff_L × B × 2` | src/model/attention.py + mla.py + swa.py |
| CUDA overhead | 默认 1.5 GB（可调） | PyTorch 2.4 + CUDA 12 经验值 |

## 关键澄清

### Lion8Bit state ≠ 5 bytes/param
- `exp_avg_int8`：1 byte/elem（per-param）
- `exp_avg_scale`：4 bytes/张量（per-tensor scalar，不是 per-element）
- 真实占比 ≈ **1 byte/param**（1B ≈ 1.86 GB，不是 9 GB）
- 见 src/optim/lion_8bit.py:153-160

### MLA latent_dim 二义性
- **参数**：用 `mla_latent_dim`（max），W_DKV/W_UK/W_UV 都是这个维度
- **KV cache / activations**：用 `get_active_latent_dim(seq_len)`，按 dynamic_compression 切片
- 1B 默认 `mla_dynamic_compression=[(2048, 64), (8192, 128)]`，seq_len=8192 时 active=128

### PagedKVCache 不省训练峰值
- Backward 需要完整 K/V（不能 streaming）
- Idle block recycling 只解决 inference 多序列泄漏
- 消融中 PagedKVCache 行的 KV bytes 必须 = 普通 KV cache

### Flash-Attention 假设
- **SDPA 已实现**（Day10 落地）：GQA/MLA 均用 `F.scaled_dot_product_attention`，
  稳态不再物化完整 fp32 [B,H_q,L,L] logits（mem-efficient 逐 tile 计算）
- 因此 `flash_attention` 默认 **True**（诚实反映现状）；`flash_attention=False` 仅用于
  估算"回退到 math backend / 未接 SDPA"的极端情况（L=8192, B=8 时每层 logits ≈ 68.7 GB fp32）
- T4 是 sm_75：跑不了原生 FlashAttention，但 **mem-efficient backend 可用**。
  全局层走 `is_causal=True`（干净路径）；SWA 层传加性 mask —— mem-efficient 支持，但
  需在真实 T4 上验证不会因 mask 形状回退到 math backend（回退则回到 False 的量级）
- 全层 checkpoint 下 flash 开关不影响稳态总量（只留残差流 B×L×D×2）

## 性能 / 稳定性要点

- **纯 Python**：无 torch CUDA 调用，CPU 即可跑
- **无 nn.Module 构造**：避免 1B 模型 OOM（Windows CPU 跑不动）
- **测试用 small config**：可与真实 nn.Module 公式对账

## Reference
- CLAUDE.md Day10 任务
- src/optim/selective_checkpoint.py:estimate_checkpoint_memory_savings
- src/model/swa.py:LayeredHybridSWA.get_window_size
- src/model/mla.py:get_active_latent_dim
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from src.model.swa import LayeredHybridSWA


# ===== 常量 =====

BYTES_BF16 = 2
BYTES_FP32 = 4
BYTES_INT8 = 1

# 默认 CUDA / PyTorch 框架开销（context + cuBLAS + caching allocator + autograd metadata）
DEFAULT_CUDA_OVERHEAD_GB = 1.5

# 默认 batch_size / seq_len（CLAUDE.md 锁定）
DEFAULT_BATCH_SIZE = 8
DEFAULT_SEQ_LEN = 8192


# ===== 配置 dataclass =====


@dataclass(frozen=True)
class TrainingOverrides:
    """训练时的超参数 + 决策（与 Base1BConfig 正交）。"""

    batch_size: int = DEFAULT_BATCH_SIZE
    seq_len: int = DEFAULT_SEQ_LEN
    optimizer_state_dtype: str = "int8"  # "int8" (Lion8Bit) 或 "fp32" (Lion fp32)
    selective_checkpoint: Optional[object] = None  # SelectiveCheckpointConfig（避免循环 import）
    swa_window_override: Optional[int] = None
    use_swa: bool = False  # 主开关：False = 全局 attention（消融基线 / 无 SWA 行）
    flash_attention: bool = True  # SDPA 已实现（mem-efficient，T4 可用）→ 默认 True（诚实）
    cuda_overhead_gb: float = DEFAULT_CUDA_OVERHEAD_GB
    grad_dtype: str = "bf16"  # "bf16" 或 "fp32"
    # 覆盖 config.attn_type（消融用：AblationStep.attn_type 经 to_overrides 带进来）。
    # None → 用 config.attn_type。放末尾避免破坏位置参数构造。
    attn_type: Optional[str] = None  # "gqa" / "mla" / None


@dataclass(frozen=True)
class ComponentBytes:
    """单个显存组件。"""

    name: str
    bytes: int
    human_gb: float

    def __repr__(self) -> str:
        return f"{self.name}: {self.human_gb:.3f} GB"


@dataclass
class MemoryBreakdown:
    """总显存分解。"""

    params_bytes: int
    grads_bytes: int
    optimizer_state_bytes: int
    activations_bytes: int
    kv_cache_bytes: int
    cuda_overhead_bytes: int
    total_bytes: int
    total_gb: float
    components: list[ComponentBytes]
    config_summary: dict

    def fits_in(self, gpu_memory_gb: float) -> bool:
        return self.total_gb <= gpu_memory_gb

    def headroom_gb(self, gpu_memory_gb: float) -> float:
        return gpu_memory_gb - self.total_gb

    def to_dict(self) -> dict:
        return {
            "params_gb": self.params_bytes / 1024**3,
            "grads_gb": self.grads_bytes / 1024**3,
            "optimizer_state_gb": self.optimizer_state_bytes / 1024**3,
            "activations_gb": self.activations_bytes / 1024**3,
            "kv_cache_gb": self.kv_cache_bytes / 1024**3,
            "cuda_overhead_gb": self.cuda_overhead_bytes / 1024**3,
            "total_gb": self.total_gb,
            "config_summary": self.config_summary,
        }


@dataclass(frozen=True)
class AblationStep:
    """Day10 消融矩阵的一步。"""

    name: str
    description: str
    attn_type: str  # "gqa" or "mla"
    use_swa: bool
    use_paged_kv: bool  # 训练时不省 VRAM（标记用）
    selective_checkpoint: object  # SelectiveCheckpointConfig（lazy import 避免循环）
    optimizer_state_dtype: str  # "int8" or "fp32"
    flash_attention: bool = True  # SDPA 已实现 → 默认 True；消融里保持与 TrainingOverrides 一致

    def to_overrides(
        self, batch_size: int = DEFAULT_BATCH_SIZE, seq_len: int = DEFAULT_SEQ_LEN
    ) -> TrainingOverrides:
        """生成对应 TrainingOverrides（paged_kv 训练时不省 VRAM，仅标记）。

        Day10 修复：带上 attn_type，estimator 才能真的按 MLA 估算 +MLA 等行。
        """
        return TrainingOverrides(
            batch_size=batch_size,
            seq_len=seq_len,
            optimizer_state_dtype=self.optimizer_state_dtype,
            selective_checkpoint=self.selective_checkpoint,
            use_swa=self.use_swa,
            flash_attention=self.flash_attention,
            attn_type=self.attn_type,
        )


# ===== 核心估算器 =====


class MemoryEstimator:
    """公式化 VRAM 估算器。"""

    def __init__(self, config, overrides: Optional[TrainingOverrides] = None) -> None:
        # Lazy import: Base1BConfig 在 src/model/transformer.py 里，避免循环
        from src.model.transformer import Base1BConfig

        if not isinstance(config, Base1BConfig):
            raise TypeError(f"config must be Base1BConfig, got {type(config).__name__}")
        self.config = config
        self.overrides = overrides if overrides is not None else TrainingOverrides()

        # Pre-compute derived（避免重复计算）
        self._total_params = self._compute_total_params()
        self._num_param_tensors = self._count_param_tensors()

    def _attn_type(self) -> str:
        """生效的 attn_type：override 优先，其次 config。

        Day10 修复：AblationStep.attn_type 之前存了但不生效（estimator 只读
        config.attn_type）→ 默认 5 步消融的 +MLA/+SWA/+PagedKV 行算的是 GQA。
        """
        t = self.overrides.attn_type
        if t is not None:
            if t not in ("gqa", "mla"):
                raise ValueError(f"unsupported attn_type override: {t!r}")
            return t
        return self.config.attn_type

    # ----- 派生量 -----

    def _compute_total_params(self) -> int:
        """计算总参数数（与 transformer.py:num_parameters_breakdown 公式一致）。"""
        D = self.config.hidden_dim
        L = self.config.num_layers
        H_q = self.config.num_query_heads
        H_kv = self.config.num_kv_heads
        D_h = self.config.head_dim
        F = self.config.ffn_dim
        V = self.config.vocab_size

        # Embed / final_norm / lm_head
        p_embed = V * D
        p_final_norm = D
        p_lm_head = 0 if self.config.tie_word_embeddings else V * D

        # Per-block
        attn_type = self._attn_type()
        if attn_type == "gqa":
            p_attn = 2 * D * H_q * D_h + 2 * D * H_kv * D_h
        elif attn_type == "mla":
            latent = self.config.mla_latent_dim
            p_attn = 2 * D * H_q * D_h + D * latent + 2 * latent * H_q * D_h
        else:
            raise ValueError(f"unsupported attn_type: {attn_type}")

        p_swiglu = 3 * D * F
        p_norm_per_block = 2 * D  # attn_norm + ffn_norm

        p_block = p_attn + p_swiglu + p_norm_per_block
        return p_embed + L * p_block + p_final_norm + p_lm_head

    def _count_param_tensors(self) -> int:
        """估算参数张量数（用于 Lion8Bit 的 per-tensor scale 计算）。

        实际张量数: embed (1) + L * (attn q/k/v/o = 4 + ffn w_gate_up/w_down = 2 + 2 norm) + final_norm (1) + lm_head (1)
        """
        L = self.config.num_layers
        if self._attn_type() == "gqa":
            per_block = 4 + 2 + 2  # attn q/k/v/o (no bias) + ffn w_gate_up/w_down + 2 norm
        else:
            per_block = 5 + 2 + 2  # attn w_q/w_dkv/w_uk/w_uv/w_o + ffn w_gate_up/w_down + 2 norm
        n = 1 + L * per_block + 1  # embed + blocks + final_norm
        if not self.config.tie_word_embeddings:
            n += 1  # lm_head
        return n

    def _active_latent_dim(self) -> int:
        """MLA active latent_dim（按 seq_len 选）。非 MLA 直接返回 latent_dim。"""
        if self._attn_type() != "mla":
            return self.config.mla_latent_dim
        dyn = self.config.mla_dynamic_compression
        if dyn is None:
            return self.config.mla_latent_dim
        seq_len = self.overrides.seq_len
        for max_len, d_c in dyn:
            if seq_len <= max_len:
                return d_c
        return self.config.mla_latent_dim

    def _swa_window_for_layer(self, layer_idx: int) -> Optional[int]:
        """返回 layer_idx 的 SWA 窗口大小；None = global。

        use_swa 是主开关：False（消融基线 / 无 SWA 行）→ 全部 global。
        swa_window_override 非空 → 所有层用它（手动覆盖，真正的 knob）。
        否则复用 config.swa_layer_buckets。
        """
        if not self.overrides.use_swa:
            return None  # 基线：全局 attention
        if self.overrides.swa_window_override is not None:
            return self.overrides.swa_window_override
        if not self.config.swa_layer_buckets:
            return None
        # 构造 LayeredHybridSWA（仅用于查找）
        try:
            swa = LayeredHybridSWA(
                [(s, e, w) for (s, e, w) in self.config.swa_layer_buckets]
            )
            return swa.get_window_size(layer_idx)
        except Exception:
            return None

    def _swa_effective_seq_len(self, layer_idx: int) -> int:
        """SWA 后的 effective seq_len = min(seq_len, window_size or seq_len)."""
        w = self._swa_window_for_layer(layer_idx)
        if w is None:
            return self.overrides.seq_len
        return min(self.overrides.seq_len, w)

    # ----- 6 个组件 -----

    def params_bytes(self) -> int:
        return self._total_params * BYTES_BF16

    def grads_bytes(self) -> int:
        bytes_per = BYTES_FP32 if self.overrides.grad_dtype == "fp32" else BYTES_BF16
        return self._total_params * bytes_per

    def optimizer_state_bytes(self) -> int:
        """Lion8Bit 或 Lion fp32 state。

        Lion8Bit: int8 (1 byte/elem) + per-tensor scale (4 bytes/tensor)
        Lion fp32: fp32 exp_avg (4 bytes/elem)
        """
        if self.overrides.optimizer_state_dtype == "int8":
            return self._total_params * BYTES_INT8 + self._num_param_tensors * BYTES_FP32
        elif self.overrides.optimizer_state_dtype == "fp32":
            return self._total_params * BYTES_FP32
        else:
            raise ValueError(
                f"unsupported optimizer_state_dtype: {self.overrides.optimizer_state_dtype}"
            )

    def activations_bytes(self) -> int:
        """激活显存。

        - checkpointed block: 仅 residual stream = B × L × D × 2
        - full block: residual + Q/K/V + FFN intermediate + FFN out
          ≈ B × L × (D + 3×H_q×D_h + 2×F + D) × 2 ≈ B × L × 48000 × 2 (GQA 1B)
        - MLA 时 attn 部分 = B × L × (D + 2×D_h + latent + 2×latent) × 2
        - 无 flash-attn 时: 额外 + B × H_q × L × L × 4 (softmax logits)
        """
        D = self.config.hidden_dim
        F = self.config.ffn_dim
        H_q = self.config.num_query_heads
        D_h = self.config.head_dim
        L = self.config.num_layers
        B = self.overrides.batch_size
        seq_len = self.overrides.seq_len

        # 单层 full activation（粗略估计，flash-attn 时不含 O(L²)）
        if self._attn_type() == "gqa":
            # residual_in + q_out + k_out + v_out + ffn_intermediate×2 + ffn_out
            # 实际：attn_norm_input (B,L,D) + q (B,L,H_q*D_h) + k (B,L,H_kv*D_h)
            #       + v (B,L,H_kv*D_h) + post_attn_residual (B,L,D)
            #       + ffn_norm_input (B,L,D) + gate (B,L,F) + up (B,L,F) + ffn_out (B,L,D)
            # 估算: B × L × (D + H_q*D_h + 2*H_kv*D_h + D + D + 2*F + D) × 2
            H_kv = self.config.num_kv_heads
            full_per_layer = (
                B
                * seq_len
                * (
                    D
                    + H_q * D_h
                    + 2 * H_kv * D_h
                    + D
                    + D
                    + 2 * F
                    + D
                )
                * BYTES_BF16
            )
        else:
            # MLA: attn 部分 = residual_in (D) + q (H_q*D_h) + c (latent)
            #      + k_up (H_q*D_h) + v_up (H_q*D_h) + post_attn (D) + ffn_norm (D) + 2F + ffn_out (D)
            # k/v 上投影各是 (B,L,H_q*D_h)（MLA 无 GQA 分组），不是 latent 量级；
            # 之前的 2*latent*D_h*H_q/D ≈ 512 严重低估（真实 2*H_q*D_h = 4096）。
            latent = self.config.mla_latent_dim
            full_per_layer = (
                B
                * seq_len
                * (
                    D
                    + D_h * H_q  # q
                    + latent  # c（w_dkv 输出，backward 保留）
                    + 2 * D_h * H_q  # k_up + v_up（上投影后全量展开）
                    + D
                    + D
                    + 2 * F
                    + D
                )
                * BYTES_BF16
            )

        # 无 flash-attn: 额外加 O(L²) softmax
        if not self.overrides.flash_attention:
            full_per_layer += B * H_q * seq_len * seq_len * BYTES_FP32

        # checkpointed 块: 仅 residual stream（attn_norm 前）
        ckpt_per_layer = B * seq_len * D * BYTES_BF16

        # 累加
        ckpt_cfg = self.overrides.selective_checkpoint
        total = 0
        for i in range(L):
            if ckpt_cfg is not None and hasattr(ckpt_cfg, "should_checkpoint") and ckpt_cfg.should_checkpoint(i):
                total += ckpt_per_layer
            else:
                total += full_per_layer
        return total

    def kv_cache_bytes(self) -> int:
        """训练时 KV cache（per layer, sum over all layers）。

        GQA:  2 × H_kv × D_h × eff_L × B × 2 bytes
        MLA:  2 × active_latent_dim × eff_L × B × 2 bytes

        Note: PagedKVCache 训练时不省 VRAM（backward 需要完整 K/V）。
        """
        D_h = self.config.head_dim
        H_kv = self.config.num_kv_heads
        B = self.overrides.batch_size
        L = self.config.num_layers

        if self._attn_type() == "gqa":
            kv_per_token = 2 * H_kv * D_h
        else:
            kv_per_token = 2 * self._active_latent_dim()

        total = 0
        for i in range(L):
            eff_L = self._swa_effective_seq_len(i)
            total += int(kv_per_token * eff_L * B * BYTES_BF16)
        return total

    def cuda_overhead_bytes(self) -> int:
        return int(self.overrides.cuda_overhead_gb * 1024**3)

    # ----- 高层 -----

    def breakdown(self) -> MemoryBreakdown:
        p = self.params_bytes()
        g = self.grads_bytes()
        o = self.optimizer_state_bytes()
        a = self.activations_bytes()
        k = self.kv_cache_bytes()
        c = self.cuda_overhead_bytes()
        total = p + g + o + a + k + c

        components = [
            ComponentBytes("params", p, p / 1024**3),
            ComponentBytes("grads", g, g / 1024**3),
            ComponentBytes("optimizer_state", o, o / 1024**3),
            ComponentBytes("activations", a, a / 1024**3),
            ComponentBytes("kv_cache", k, k / 1024**3),
            ComponentBytes("cuda_overhead", c, c / 1024**3),
        ]
        summary = {
            "attn_type": self._attn_type(),
            "batch_size": self.overrides.batch_size,
            "seq_len": self.overrides.seq_len,
            "num_layers": self.config.num_layers,
            "hidden_dim": self.config.hidden_dim,
            "optimizer_state_dtype": self.overrides.optimizer_state_dtype,
            "flash_attention": self.overrides.flash_attention,
            "total_params": self._total_params,
            "checkpointed_layers": (
                sum(1 for i in range(self.config.num_layers)
                    if self.overrides.selective_checkpoint is not None
                    and hasattr(self.overrides.selective_checkpoint, "should_checkpoint")
                    and self.overrides.selective_checkpoint.should_checkpoint(i))
                if self.overrides.selective_checkpoint is not None
                else 0
            ),
        }
        return MemoryBreakdown(
            params_bytes=p,
            grads_bytes=g,
            optimizer_state_bytes=o,
            activations_bytes=a,
            kv_cache_bytes=k,
            cuda_overhead_bytes=c,
            total_bytes=total,
            total_gb=total / 1024**3,
            components=components,
            config_summary=summary,
        )

    def total_gb(self) -> float:
        return self.breakdown().total_gb

    def fits_in_t4(self) -> bool:
        return self.breakdown().fits_in(16.0)


# ===== 消融矩阵 =====


def _build_default_ablation_steps():
    """构造 5 步消融（lazy import SelectiveCheckpointConfig 避免循环）。"""
    from src.optim.selective_checkpoint import SelectiveCheckpointConfig

    return [
        AblationStep(
            name="baseline",
            description="GQA + no SWA + no checkpoint + Lion fp32",
            attn_type="gqa",
            use_swa=False,
            use_paged_kv=False,
            selective_checkpoint=SelectiveCheckpointConfig(enabled=False),
            optimizer_state_dtype="fp32",
        ),
        AblationStep(
            name="+MLA",
            description="MLA + no SWA + no checkpoint + Lion fp32",
            attn_type="mla",
            use_swa=False,
            use_paged_kv=False,
            selective_checkpoint=SelectiveCheckpointConfig(enabled=False),
            optimizer_state_dtype="fp32",
        ),
        AblationStep(
            name="+SWA",
            description="MLA + LayeredHybridSWA(0-19 w=4096) + Lion fp32",
            attn_type="mla",
            use_swa=True,
            use_paged_kv=False,
            selective_checkpoint=SelectiveCheckpointConfig(enabled=False),
            optimizer_state_dtype="fp32",
        ),
        AblationStep(
            name="+PagedKV",
            description="MLA + SWA + PagedKVCache (idle recycling, training no saving) + Lion fp32",
            attn_type="mla",
            use_swa=True,
            use_paged_kv=True,
            selective_checkpoint=SelectiveCheckpointConfig(enabled=False),
            optimizer_state_dtype="fp32",
        ),
        AblationStep(
            name="+Checkpoint+8bitLion",
            description="Full combo + SelectiveCheckpoint(every_n=1) + Lion8Bit",
            attn_type="mla",
            use_swa=True,
            use_paged_kv=True,
            selective_checkpoint=SelectiveCheckpointConfig(enabled=True, every_n=1, start_from=0),
            optimizer_state_dtype="int8",
        ),
    ]


DEFAULT_ABLATION_STEPS = _build_default_ablation_steps()