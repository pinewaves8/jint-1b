"""Build the Colab notebooks as JSON .ipynb files.

Usage:
    python -m tools.build_colab_notebooks

Produces:
    notebooks/colab_day10_ablation.ipynb
    notebooks/colab_pretrain_stage1.ipynb
    notebooks/colab_stage0_data.ipynb
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


# ===== Helpers =====


def _md(text: str) -> dict:
    lines = text.strip("\n").splitlines()
    # nbformat 约定：每个 source 字符串代表一行，行末带 '\n'（最后一行除外）
    # 不补 '\n' 的版本在 Colab 上会失去换行，整段被串成一行
    src = [ln + "\n" for ln in lines[:-1]] + [lines[-1]] if lines else []
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": src,
    }


def _code(text: str) -> dict:
    lines = text.strip("\n").splitlines()
    src = [ln + "\n" for ln in lines[:-1]] + [lines[-1]] if lines else []
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src,
    }


def _wrap_nb(cells: Iterable[dict]) -> dict:
    return {
        "cells": list(cells),
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
            "colab": {
                "provenance": [],
                "gpuType": "T4",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


# ===== Notebook 1: Day10 Ablation =====


DAY10_NB = [
    _md(
        """
# Day10 — 显存优化消融（5 步 vs T4 16G）

## 目标

用真实 Colab T4 跑 5 步消融，验证 `src/eval/memory_estimator.py` 的公式预测，
校准 `DEFAULT_CUDA_OVERHEAD_GB` 等常量。

## 决策（用户授权）

- batch=8, seq=4096 起步（estimator 13.85 GB FITS）
- baseline 消融用 batch=1（必然 OOM，但要看 OOM 峰值 → 评估 partial 显存占用）

## 前置

1. Colab 选 T4 runtime（菜单：Runtime → Change runtime type → T4 GPU）
2. 运行 cell 1 拉代码
3. cell 2~5 自动跑完 5 步
4. 把最后一张表（实测 vs estimator）贴回终端 A 校准
"""
    ),
    _code(
        """
# ===== Cell 1: 拉代码 + 装依赖 =====
import os, subprocess, sys

REPO_URL = "https://github.com/peter-woo/jint-1b.git"  # ← 改成你的 repo
WORKDIR = "/content/jint-1b"

if not os.path.isdir(WORKDIR):
    !git clone {REPO_URL} {WORKDIR}
%cd {WORKDIR}
!pip install -e . --quiet

# torch CUDA sanity
import torch
print(f"torch={torch.__version__}, CUDA={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU={torch.cuda.get_device_name(0)}, "
          f"VRAM={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
"""
    ),
    _code(
        """
# ===== Cell 2: estimator 预测（与本地一致）=====
import sys
sys.path.insert(0, "/content/jint-1b")

from src.eval.memory_estimator import (
    DEFAULT_ABLATION_STEPS, MemoryEstimator, TrainingOverrides,
)
from src.model.transformer import Base1BConfig

cfg_gqa = Base1BConfig()  # attn_type=gqa 默认
cfg_mla = Base1BConfig(
    attn_type="mla",
    mla_latent_dim=256,
    mla_dynamic_compression=[(2048, 64), (8192, 128)],
    swa_layer_buckets=[(0, 20, 4096), (20, 26, None)],
)

print(f"{'Step':<28} | {'Params':>6} | {'Grads':>6} | {'Opt':>6} | "
      f"{'Activ':>6} | {'KV':>6} | {'OH':>5} | {'Total':>6} | vs T4 16G")
print("-" * 110)
for i, step in enumerate(DEFAULT_ABLATION_STEPS):
    cfg = cfg_gqa if i == 0 else cfg_mla
    bd = MemoryEstimator(cfg, step.to_overrides()).breakdown()
    fits = "FITS" if bd.fits_in(16.0) else "OVERFLOW"
    print(f"{step.name:<28} | {bd.params_bytes/1024**3:>6.2f} | "
          f"{bd.grads_bytes/1024**3:>6.2f} | "
          f"{bd.optimizer_state_bytes/1024**3:>6.2f} | "
          f"{bd.activations_bytes/1024**3:>6.2f} | "
          f"{bd.kv_cache_bytes/1024**3:>6.2f} | "
          f"{bd.cuda_overhead_bytes/1024**3:>5.2f} | "
          f"{bd.total_gb:>6.2f} | {fits}")
"""
    ),
    _code(
        """
# ===== Cell 3: 5 步消融实测（每步跑 10 个 step，记 max_memory_allocated）=====
import torch
import gc
import time
from src.model.transformer import Base1BConfig, Transformer1B
from src.optim.lion_8bit import Lion8Bit
from src.optim.selective_checkpoint import SelectiveCheckpointConfig
from src.optim.schedule import CosineWarmupScheduler
from src.optim.weight_decay import split_param_groups

# 工具：跑 10 step + 记峰值
def measure_step(name, model, optimizer, scheduler, batch_size, seq_len):
    if not torch.cuda.is_available():
        print(f"{name}: CUDA 不可用，跳过")
        return None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        x = torch.randint(0, 32006, (batch_size, seq_len), device="cuda")
        targets = torch.randint(0, 32006, (batch_size, seq_len), device="cuda")
        model.cuda().train()
        param_groups = split_param_groups(model, weight_decay=0.1)
        opt = Lion8Bit(param_groups, lr=2e-4, use_8bit=False)  # baseline 用 fp32
        t0 = time.time()
        for step in range(10):
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        peak_gb = torch.cuda.max_memory_allocated() / 1024**3
        elapsed = time.time() - t0
        print(f"{name}: peak={peak_gb:.2f} GB, 10 steps in {elapsed:.2f}s")
        return peak_gb
    except torch.cuda.OutOfMemoryError as e:
        peak_gb = torch.cuda.max_memory_allocated() / 1024**3
        print(f"{name}: OOM at peak={peak_gb:.2f} GB")
        return peak_gb
    finally:
        del model, opt
        gc.collect()
        torch.cuda.empty_cache()

# Step 1: baseline (GQA + no ckpt + Lion fp32, batch=1 必爆但看峰值)
print("\\n=== Step 1: baseline (GQA + fp32 + no ckpt, batch=1) ===")
cfg = Base1BConfig(attn_type="gqa")
m = Transformer1B(cfg)
m1_peak = measure_step("baseline", m, None, None, batch_size=1, seq_len=8192)

# Step 2: +MLA
print("\\n=== Step 2: +MLA (batch=1, seq=8192) ===")
cfg = Base1BConfig(
    attn_type="mla", mla_latent_dim=256,
    mla_dynamic_compression=[(2048, 64), (8192, 128)],
)
m = Transformer1B(cfg)
m2_peak = measure_step("+MLA", m, None, None, batch_size=1, seq_len=8192)
"""
    ),
    _code(
        """
# ===== Cell 4: +SWA / +Checkpoint+8bitLion (batch=8) =====
import torch, gc, time
from src.model.transformer import Base1BConfig, Transformer1B
from src.optim.lion_8bit import Lion8Bit
from src.optim.selective_checkpoint import (
    SelectiveCheckpointConfig, apply_selective_checkpoint_to_blocks,
)
from src.optim.weight_decay import split_param_groups

def measure_full(name, model, ckpt_cfg, batch_size, seq_len, use_8bit):
    if not torch.cuda.is_available():
        return None
    if ckpt_cfg is not None:
        apply_selective_checkpoint_to_blocks(model.blocks, ckpt_cfg)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        x = torch.randint(0, 32006, (batch_size, seq_len), device="cuda")
        targets = torch.randint(0, 32006, (batch_size, seq_len), device="cuda")
        model.cuda().train()
        groups = split_param_groups(model, weight_decay=0.1)
        opt = Lion8Bit(groups, lr=2e-4, use_8bit=use_8bit)
        t0 = time.time()
        for step in range(10):
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        peak_gb = torch.cuda.max_memory_allocated() / 1024**3
        elapsed = time.time() - t0
        print(f"{name}: peak={peak_gb:.2f} GB, 10 steps in {elapsed:.2f}s "
              f"({elapsed*100/10:.1f} ms/step)")
        return peak_gb
    except torch.cuda.OutOfMemoryError:
        peak_gb = torch.cuda.max_memory_allocated() / 1024**3
        print(f"{name}: OOM at peak={peak_gb:.2f} GB")
        return peak_gb
    finally:
        del model, opt
        gc.collect()
        torch.cuda.empty_cache()

# Step 3: +SWA (MLA + LayeredHybridSWA)
print("\\n=== Step 3: +SWA (MLA + swa, batch=1, seq=8192) ===")
cfg = Base1BConfig(
    attn_type="mla", mla_latent_dim=256,
    mla_dynamic_compression=[(2048, 64), (8192, 128)],
    swa_layer_buckets=[(0, 20, 4096), (20, 26, None)],
)
m = Transformer1B(cfg)
m3_peak = measure_full("+SWA", m, None, batch_size=1, seq_len=8192, use_8bit=False)

# Step 4: +Checkpoint+8bitLion (batch=8, seq=4096 — 用户授权)
print("\\n=== Step 4: +Checkpoint+8bitLion (batch=8, seq=4096) ===")
cfg = Base1BConfig(
    attn_type="mla", mla_latent_dim=256,
    mla_dynamic_compression=[(2048, 64), (8192, 128)],
    swa_layer_buckets=[(0, 20, 4096), (20, 26, None)],
)
m = Transformer1B(cfg)
ckpt_cfg = SelectiveCheckpointConfig(enabled=True, every_n=1, start_from=0)
m4_peak = measure_full("+Ckpt+8bitLion(b=8,L=4096)", m, ckpt_cfg,
                        batch_size=8, seq_len=4096, use_8bit=True)

# Step 5: +Checkpoint+8bitLion (batch=8, seq=8192 — borderline)
print("\\n=== Step 5: +Checkpoint+8bitLion (batch=8, seq=8192, borderline) ===")
cfg = Base1BConfig(
    attn_type="mla", mla_latent_dim=256,
    mla_dynamic_compression=[(2048, 64), (8192, 128)],
    swa_layer_buckets=[(0, 20, 4096), (20, 26, None)],
)
m = Transformer1B(cfg)
m5_peak = measure_full("+Ckpt+8bitLion(b=8,L=8192)", m, ckpt_cfg,
                        batch_size=8, seq_len=8192, use_8bit=True)
"""
    ),
    _md(
        """
## 把以下结果贴回终端 A 校准 estimator

输出格式：
```
Step 1 baseline    peak = ___ GB
Step 2 +MLA        peak = ___ GB
Step 3 +SWA        peak = ___ GB
Step 4 +Ckpt+8bit (b=8,L=4096) peak = ___ GB
Step 5 +Ckpt+8bit (b=8,L=8192) peak = ___ GB (或 OOM)
```

校准项：
- 若实测 peak 比 estimator 预测高 > 1 GB → 调高 `DEFAULT_CUDA_OVERHEAD_GB`
- 若实测 peak < estimator 预测 → 可收紧 overhead 1.0 GB 验证
- 若 Step 4 (b=8, L=4096) 实测 ≤ 14.5 GB → 启动 Day11-12 真实训练
- 若 Step 5 OOM → 切 micro_batch=4 + grad_accum=2（参 [[day10-calibration-and-gaps]]）
"""
    ),
]


# ===== Notebook 2: Stage 1 Pretrain (smoke test 50 steps) =====


STAGE1_NB = [
    _md(
        """
# Day11-12 — Stage 1 预训练（smoke test 50 steps）

## 配置（用户授权）

- batch_size=8, micro_batch_size=2, grad_accum_steps=4
- seq_len=4096（estimator 13.85 GB FITS）
- Lion8Bit + CosineWarmupScheduler (peak 2e-4, warmup 1000)
- SelectiveCheckpoint(every_n=1)
- MLA + LayeredHybridSWA(0-20 w=4096, 20-26 global)

## 跑法

1. Cell 1~3：setup + 构造模型/优化器/数据
2. Cell 4：50 step 冒烟（验证整条链：forward → backward → Lion8Bit → checkpoint 落盘）
3. Cell 5：从 checkpoint 恢复 50 step（验证断点续训）
4. Cell 6：清理 + 下一步
"""
    ),
    _code(
        """
# ===== Cell 1: 拉代码 + Drive 挂载（checkpoint 落 Drive，断线不丢）=====
import os, subprocess

REPO_URL = "https://github.com/peter-woo/jint-1b.git"
WORKDIR = "/content/jint-1b"
DRIVE_CKPT = "/content/drive/MyDrive/jint-1b-checkpoints"

if not os.path.isdir(WORKDIR):
    !git clone {REPO_URL} {WORKDIR}
%cd {WORKDIR}
!pip install -e . --quiet

# Drive 挂载（checkpoint 持久化）
from google.colab import drive
drive.mount('/content/drive')
os.makedirs(DRIVE_CKPT, exist_ok=True)

# Sidecar 路径：约定放 Drive 上（与本地阶段 0 产物路径一致）
SIDECAR_DIR = "/content/drive/MyDrive/jint-1b-sidecars"
os.makedirs(SIDECAR_DIR, exist_ok=True)

import torch
print(f"torch={torch.__version__}, CUDA={torch.cuda.is_available()}, "
      f"GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")
"""
    ),
    _code(
        """
# ===== Cell 2: 构造 Base1BConfig + TrainingOverrides（按用户授权）=====
from src.model.transformer import Base1BConfig
from src.optim.selective_checkpoint import SelectiveCheckpointConfig

cfg = Base1BConfig(
    attn_type="mla",
    mla_latent_dim=256,
    mla_dynamic_compression=[(2048, 64), (8192, 128)],
    swa_layer_buckets=[(0, 20, 4096), (20, 26, None)],
)
print(f"config: {cfg.num_layers}L x {cfg.hidden_dim}D, "
      f"MLA active={cfg.mla_dynamic_compression}")

# sanity：estimator 预测
from src.eval.memory_estimator import MemoryEstimator, TrainingOverrides
overrides = TrainingOverrides(
    batch_size=8, seq_len=4096,
    optimizer_state_dtype="int8",
    selective_checkpoint=SelectiveCheckpointConfig(enabled=True, every_n=1),
    use_swa=True,
    flash_attention=True,
)
bd = MemoryEstimator(cfg, overrides).breakdown()
print(f"\\nestimator 预测: total={bd.total_gb:.2f} GB, "
      f"fits_in(16.0)={bd.fits_in(16.0)}")
print(f"  params={bd.params_bytes/1024**3:.2f}, grads={bd.grads_bytes/1024**3:.2f}, "
      f"opt={bd.optimizer_state_bytes/1024**3:.2f}")
print(f"  activ={bd.activations_bytes/1024**3:.2f}, kv={bd.kv_cache_bytes/1024**3:.2f}, "
      f"oh={bd.cuda_overhead_bytes/1024**3:.2f}")
"""
    ),
    _code(
        """
# ===== Cell 3: 模型 + 优化器 + scheduler + 数据 loader =====
import torch
from src.model.transformer import Transformer1B
from src.optim.lion_8bit import Lion8Bit
from src.optim.schedule import CosineWarmupScheduler
from src.optim.weight_decay import split_param_groups
from src.optim.selective_checkpoint import apply_selective_checkpoint_to_blocks

# 模型（构造后立即选择性 checkpoint 置位）
model = Transformer1B(cfg)
ckpt_cfg = SelectiveCheckpointConfig(enabled=True, every_n=1, start_from=0)
apply_selective_checkpoint_to_blocks(model.blocks, ckpt_cfg)
model.cuda()

# 优化器（Lion8Bit + weight decay 解耦）
param_groups = split_param_groups(model, weight_decay=0.1)
optimizer = Lion8Bit(param_groups, lr=2e-4, use_8bit=True)

# scheduler（warmup 1000, cosine 到 min 2e-5）
scheduler = CosineWarmupScheduler(
    optimizer, warmup_steps=1000, total_steps=50000,
    peak_lr=2e-4, min_lr_ratio=0.1,
)
print(f"params: {sum(p.numel() for p in model.parameters()) / 1e9:.3f}B")

# 数据：从 Drive sidecar 加载
from src.data.dataset import PackedDataset
from src.data.sampler import IndexedBatchSampler
from src.data.collate import collate_packed_sequences

# 约定 sidecar 路径与本地阶段 0 产物一致
sidecar_files = sorted(
    [f"{SIDECAR_DIR}/{f}" for f in os.listdir(SIDECAR_DIR) if f.endswith(".npy")]
)
if not sidecar_files:
    raise RuntimeError(f"未找到 sidecar（{SIDECAR_DIR}/*.npy）—— "
                       "先跑 colab_stage0_data.ipynb 生成 tokens.npy + sidecar")

# 找 bin + 配套 sidecar
bin_path = next(f for f in sidecar_files if f.endswith("tokens.npy"))
src_path = bin_path.replace("tokens.npy", "sidecar_src.npy")
doc_path = bin_path.replace("tokens.npy", "sidecar_doc.npy")

dataset = PackedDataset(
    bin_path=bin_path,
    src_path=src_path if os.path.exists(src_path) else None,
    doc_path=doc_path if os.path.exists(doc_path) else None,
)
sampler = IndexedBatchSampler(dataset, batch_size=8, seed=42)

# 简单 DataLoader（无 pin_memory num_workers 时 Colab 也跑得动）
from torch.utils.data import DataLoader
loader = DataLoader(
    dataset, batch_sampler=sampler, collate_fn=collate_packed_sequences,
    num_workers=0, pin_memory=False,
)
print(f"dataset: {len(dataset)} samples, sampler: {len(sampler)} batches")
print(f"  bin:   {bin_path}")
print(f"  src:   {src_path}")
print(f"  doc:   {doc_path}")
"""
    ),
    _code(
        """
# ===== Cell 4: 50 step 冒烟（写 checkpoint 到 Drive）=====
import time
from src.train.pretrain_loop import PretrainLoop, PretrainLoopConfig, save_checkpoint

loop_cfg = PretrainLoopConfig(
    output_dir=DRIVE_CKPT,         # checkpoint 落 Drive
    max_steps=50,
    log_every=10,
    save_every=50,
    dtype=torch.bfloat16,
    device="cuda",
    use_selective_checkpoint=True,  # 已通过 apply_*_to_blocks 置位
    save_optimizer=True,
    save_scheduler=True,
    save_rng=True,
    checkpoint_keep=3,
    skip_on_nan=True,
    grad_clip=1.0,
)

loop = PretrainLoop(
    model=model, optimizer=optimizer, scheduler=scheduler,
    loss_fn=lambda logits, targets, batch=None: torch.nn.functional.cross_entropy(
        logits.view(-1, logits.size(-1)), targets.view(-1)
    ),
    train_loader=loader, config=loop_cfg,
)
t0 = time.time()
final_step = loop.run(start_step=0)
elapsed = time.time() - t0
print(f"\\n[smoke] 50 steps in {elapsed:.1f}s "
      f"({elapsed*1000/50:.1f} ms/step, final_step={final_step})")

import torch as _t
if _t.cuda.is_available():
    print(f"peak VRAM: {_t.cuda.max_memory_allocated() / 1024**3:.2f} GB")
"""
    ),
    _code(
        """
# ===== Cell 5: 从 checkpoint 恢复 50 step（验证断点续训）=====
import shutil
from src.train.pretrain_loop import load_checkpoint

# 找最新 checkpoint
ckpts = sorted([d for d in os.listdir(DRIVE_CKPT) if d.startswith("checkpoint-")])
if not ckpts:
    raise RuntimeError(f"无 checkpoint 于 {DRIVE_CKPT}")
latest = f"{DRIVE_CKPT}/{ckpts[-1]}"
print(f"恢复 from: {latest}")

# 新 model + optimizer + scheduler（验证 load_state_dict 路径）
model2 = Transformer1B(cfg)
apply_selective_checkpoint_to_blocks(model2.blocks, ckpt_cfg)
groups2 = split_param_groups(model2, weight_decay=0.1)
optimizer2 = Lion8Bit(groups2, lr=2e-4, use_8bit=True)
scheduler2 = CosineWarmupScheduler(
    optimizer2, warmup_steps=1000, total_steps=50000,
    peak_lr=2e-4, min_lr_ratio=0.1,
)

step_loaded = load_checkpoint(latest, model2, optimizer2, scheduler2)
print(f"loaded step={step_loaded}")
assert step_loaded == 49, f"expected step 49, got {step_loaded}"

# 再跑 50 step (50 ~ 99)
loop_cfg2 = PretrainLoopConfig(
    output_dir=DRIVE_CKPT, max_steps=100,
    log_every=10, save_every=50, dtype=torch.bfloat16,
    device="cuda", use_selective_checkpoint=True,
    save_optimizer=True, save_scheduler=True, save_rng=True,
    checkpoint_keep=3, skip_on_nan=True, grad_clip=1.0,
)
loop2 = PretrainLoop(
    model=model2, optimizer=optimizer2, scheduler=scheduler2,
    loss_fn=lambda logits, targets, batch=None: torch.nn.functional.cross_entropy(
        logits.view(-1, logits.size(-1)), targets.view(-1)
    ),
    train_loader=loader, config=loop_cfg2,
)
final_step = loop2.run(start_step=50)
print(f"\\n[resume] step {step_loaded} -> {final_step} 完成")
"""
    ),
    _md(
        """
## 验收清单

- [ ] Cell 4 50 step 跑完，平均 < 800 ms/step（T4 估算）
- [ ] Cell 4 实测 peak VRAM ≤ 14.5 GB（estimator 13.85 GB + 余量）
- [ ] Cell 5 从 `checkpoint-00000049` 恢复，跑 50~99 步不抛错
- [ ] Drive 上有 `checkpoint-00000049/` + `checkpoint-00000099/`

## 通过后

进入 Day11-12 真实训练（max_steps=50000），Stage 2（Day13-14）切 seq=8192 + 长文本加权 loss。
"""
    ),
]


# ===== Notebook 3: Stage 0 Data Pipeline =====


STAGE0_NB = [
    _md(
        """
# Day10 — Stage 0 数据管线（10K docs 冒烟 → Drive）

## 目标

在 Colab T4 端到端跑通：下载 → 训练 BPE → tokenize + pack → sidecar → Drive。

产出落 Drive `MyDrive/jint-1b-data/`：
- `tokenizer/tokenizer.json` — Day2 BPE（smoke 级：11M tokens 训出）
- `bin/tokens.npy` — packed uint16 array (N, 4096)
- `bin/sidecar_doc.npy` — 每 token 所属 doc 长度
- `bin/sidecar_src.npy` — 每行 source_id（fineweb=0）

## 配置（用户授权，对应 [[day10-colab-cutover-decisions]]）

- 数据源：FineWeb-Edu sample-100BT
- 文档数：10K（冒烟量；BPE 训练数据不够 production，但够验证管线）
- seq_len：4096（estimator 13.85 GB FITS）

## 耗时估算

| Step | 估算时间 |
|---|---|
| Cell 2 git clone + pip | ~30 s |
| Cell 3 Drive mount | ~10 s |
| Cell 4 下载 10K docs | ~3~5 min |
| Cell 5 训练 BPE（11M tokens, 31944 merges）| ~10~20 min |
| Cell 6 preprocess（tokenize + pack + dedup）| ~3~5 min |
| Cell 7 precompute sidecars（doc_lengths 扫描）| ~1~3 min |
| Cell 8 复制到 Drive | ~30 s |
| **合计** | **~25~35 min** |

## 衔接

跑完且 Drive 上有 4 个产物 → `colab_pretrain_stage1.ipynb` Cell 3 自动加载。
"""
    ),
    _md("## Cell 1 — 拉代码 + 装依赖"),
    _code(
        """
import os

REPO_URL = "https://github.com/peter-woo/jint-1b.git"
WORKDIR = "/content/jint-1b"

if not os.path.isdir(WORKDIR):
    !git clone {REPO_URL} {WORKDIR} --depth 1
%cd {WORKDIR}
!pip install -e . --quiet

import torch
print(f"torch={torch.__version__}, CUDA={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU={torch.cuda.get_device_name(0)}, "
          f"VRAM={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
"""
    ),
    _md("## Cell 2 — 挂 Drive + 约定路径"),
    _code(
        """
from google.colab import drive
drive.mount('/content/drive')

DRIVE_DATA = "/content/drive/MyDrive/jint-1b-data"
os.makedirs(f"{DRIVE_DATA}/tokenizer", exist_ok=True)
os.makedirs(f"{DRIVE_DATA}/bin", exist_ok=True)

print(f"DRIVE_DATA = {DRIVE_DATA}")
print(f"  tokenizer: {DRIVE_DATA}/tokenizer/")
print(f"  bin:       {DRIVE_DATA}/bin/")
"""
    ),
    _md("## Cell 3 — 下载 10K docs（HF 流式）"),
    _code(
        """
import os
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "600"  # 10 min timeout

!mkdir -p data/raw

# fineweb_edu = HuggingFaceFW/fineweb-edu sample-100BT
# score >= 3.0 + min/max chars filter 由 download_data.py 自动应用
!python -m tools.download_data --source fineweb_edu --max_docs 10000 --output_dir data/raw 2>&1 | tail -10

print("\\n=== raw.jsonl ===")
!ls -lh data/raw/raw.jsonl
!wc -l data/raw/raw.jsonl
"""
    ),
    _md("## Cell 4 — 训练 BPE（CPU，单进程）"),
    _code(
        """
# 11M tokens / 31944 merges，Colab CPU ~10~20 min
# 输出：data/tokenizer/tokenizer.json (~10~15 MB) + smoke test
!python -m tools.train_tokenizer --corpus data/raw/raw.jsonl --out data/tokenizer 2>&1 | tail -40

print("\\n=== tokenizer ===")
!ls -lh data/tokenizer/
"""
    ),
    _md("## Cell 5 — tokenize + pack（preprocess.py 完整管线）"),
    _code(
        """
# 流程：quality filter → MinHash dedup → batch tokenize → pack to (N, 4096) uint16
!mkdir -p data/bin

!python -m tools.preprocess \\
    --source fineweb_edu \\
    --raw_jsonl data/raw/raw.jsonl \\
    --tokenizer_path data/tokenizer/tokenizer.json \\
    --output_dir data/bin \\
    --seq_len 4096 \\
    --num_workers 2 2>&1 | tail -20

print("\\n=== bin ===")
!ls -lh data/bin/
"""
    ),
    _md("## Cell 6 — 预计算 sidecar（doc_lengths + source_labels）"),
    _code(
        """
# doc_lengths: (N, 4096) float32，每 token 所属 doc 累计长度（EOS=32000 处归零）
# source_labels: (N,) uint8，fineweb_edu=0
!python -m tools.precompute_sidecars \\
    --bin data/bin/tokens.npy \\
    --source 0 \\
    --eos_id 32000 \\
    --doc_out data/bin/sidecar_doc.npy \\
    --src_out data/bin/sidecar_src.npy 2>&1 | tail -20

print("\\n=== bin (含 sidecar) ===")
!ls -lh data/bin/
"""
    ),
    _md("## Cell 7 — 复制到 Drive + sanity check"),
    _code(
        """
import shutil

# 1) tokenizer（整个目录）
shutil.rmtree(f"{DRIVE_DATA}/tokenizer", ignore_errors=True)
shutil.copytree("data/tokenizer", f"{DRIVE_DATA}/tokenizer")
print(f"[copy] tokenizer/ → {DRIVE_DATA}/tokenizer/")

# 2) bin 4 个文件
copied = []
for fn in ["tokens.npy", "sidecar_doc.npy", "sidecar_src.npy", "preprocess_summary.json"]:
    src = f"data/bin/{fn}"
    if os.path.exists(src):
        shutil.copy(src, f"{DRIVE_DATA}/bin/{fn}")
        copied.append(fn)
        print(f"[copy] {fn} → {DRIVE_DATA}/bin/")

# 3) 验证
print(f"\\n=== Drive 最终内容 ===")
print(f"{DRIVE_DATA}/tokenizer/:")
!ls -lh {DRIVE_DATA}/tokenizer/
print(f"\\n{DRIVE_DATA}/bin/:")
!ls -lh {DRIVE_DATA}/bin/

# 4) sanity：sidecar.shape 与 bin.shape 对齐
import numpy as np
bin_arr = np.load(f"{DRIVE_DATA}/bin/tokens.npy", mmap_mode="r")
doc_arr = np.load(f"{DRIVE_DATA}/bin/sidecar_doc.npy", mmap_mode="r")
src_arr = np.load(f"{DRIVE_DATA}/bin/sidecar_src.npy", mmap_mode="r")
print(f"\\n[sanity] tokens: {bin_arr.shape} {bin_arr.dtype}")
print(f"[sanity] doc:    {doc_arr.shape} {doc_arr.dtype}")
print(f"[sanity] src:    {src_arr.shape} {src_arr.dtype} (unique={np.unique(src_arr).tolist()})")
assert bin_arr.shape[0] == doc_arr.shape[0] == src_arr.shape[0], "N 不一致"
assert bin_arr.shape[1] == doc_arr.shape[1], "L 不一致"
print(f"\\n[OK] 4 文件已落 Drive，shape 一致")
"""
    ),
    _md(
        """
## 验收清单

- [ ] Cell 4 输出 `tokenizer.json` ~10~15 MB，smoke roundtrip 通过
- [ ] Cell 5 输出 `tokens.npy` ~20 MB（10K docs / 4096 seq_len，~10M tokens × 2 bytes）
- [ ] Cell 6 输出 `sidecar_doc.npy` (N, 4096) float32 + `sidecar_src.npy` (N,) uint8
- [ ] Cell 7 复制成功，Drive 4 个文件都在；sanity check shape 一致
- [ ] Drive 路径：`/content/drive/MyDrive/jint-1b-data/`

## 通过后

直接打开 `colab_pretrain_stage1.ipynb`，Cell 3 自动从 Drive 加载 sidecar 跑 50 step 冒烟。
"""
    ),
]


def build() -> None:
    nb_dir = Path(__file__).resolve().parent.parent / "notebooks"
    nb_dir.mkdir(parents=True, exist_ok=True)

    p1 = nb_dir / "colab_day10_ablation.ipynb"
    p1.write_text(json.dumps(_wrap_nb(DAY10_NB), indent=1, ensure_ascii=False),
                  encoding="utf-8")
    print(f"wrote {p1}")

    p2 = nb_dir / "colab_pretrain_stage1.ipynb"
    p2.write_text(json.dumps(_wrap_nb(STAGE1_NB), indent=1, ensure_ascii=False),
                  encoding="utf-8")
    print(f"wrote {p2}")

    p3 = nb_dir / "colab_stage0_data.ipynb"
    p3.write_text(json.dumps(_wrap_nb(STAGE0_NB), indent=1, ensure_ascii=False),
                  encoding="utf-8")
    print(f"wrote {p3}")


if __name__ == "__main__":
    build()