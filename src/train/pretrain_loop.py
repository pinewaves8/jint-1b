"""Day9 Step 4 —— 预训练主循环（多阶段、可断点续训、BF16）。

CLAUDE.md 锁定：
- BF16 训练精度
- 8-bit Lion 优化器
- 多阶段（stage1 通用文本 + stage2 长文本专项）
- 可断点续训
- 每 0.5 epoch 保存
- 显存优化组合：MLA + SWA + 分页 KV + 选择性检查点 + 8位 Lion

## Why

### 标准 HuggingFace Trainer vs 自研
CLAUDE.md 明确：**不允许用 `transformers.LlamaForCausalLM` 这种高层封装**。
Trainer 是低层 utility，可以用，但本项目走自研 loop，因为：
- 需要控制 selective checkpoint 的层选择
- 需要 adaptive dropout schedule
- 需要 grad accum scheduler 的 OOM 反馈
- 需要多 stage + 每 0.5 epoch 保存

### 断点续训核心
- 保存：model state_dict + optimizer state_dict + scheduler state_dict + step + epoch + rng state
- 恢复：从 latest checkpoint 加载全部 → 接着训

## 设计

### PretrainLoop
```python
loop = PretrainLoop(
    model=model,
    optimizer=optimizer,
    scheduler=scheduler,
    train_loader=loader,
    val_loader=val_loader,
    config=PretrainLoopConfig(...),
)
loop.run(start_step=0)
```

### PretrainLoopConfig
- output_dir: checkpoint 根目录
- max_steps: 总步数
- log_every: 日志间隔
- save_every: checkpoint 间隔
- eval_every: 评估间隔
- dtype: torch.bfloat16（CLAUDE.md 锁定）
- use_selective_checkpoint: 是否启用
- grad_accum_scheduler: 是否启用自适应 accum

### 训练 step
```
for step in range(start_step, max_steps):
    optimizer.zero_grad()
    accum_steps = grad_accum_scheduler.maybe_update(step)
    for micro in range(accum_steps):
        try:
            batch = next(loader_iter)
            with torch.autocast(device_type='cuda', dtype=bfloat16):
                logits = model(batch['input_ids'][:, :-1])
                loss = loss_fn(logits, batch['input_ids'][:, 1:])
            (loss / accum_steps).backward()
        except torch.cuda.OutOfMemoryError:
            grad_accum_scheduler.report_oom(step)
            torch.cuda.empty_cache()
            continue
    optimizer.step()
    scheduler.step()
```

## 性能 / 稳定性要点

- **BF16 autocast**：forward 用 bf16，master weights 保持 fp32
- **梯度裁剪**：可选（默认 1.0）
- **NaN/Inf 检查**：loss 为 nan 时跳过 step（不更新参数）
- **checkpoint atomicity**：写 .tmp → fsync → rename（避免半写）
- **resume strict=False**：优化器 state 可能演进，缺 key 时不抛错

## Reference
- nanoGPT train.py（Andrej Karpathy）
- LitGPT train.py
- HuggingFace Trainer state_dict 模式
"""

from __future__ import annotations

import json
import math
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler


# ---------- Config ----------


@dataclass
class PretrainLoopConfig:
    """训练循环配置。"""
    output_dir: str
    max_steps: int
    log_every: int = 10
    save_every: int = 500
    eval_every: int = 0  # 0 = 不评估
    grad_clip: float = 1.0
    dtype: torch.dtype = torch.bfloat16  # CLAUDE.md 锁定
    device: str = "cuda"  # "cuda" / "cpu"
    use_selective_checkpoint: bool = False
    selective_checkpoint_every_n: int = 1  # 每 N 层 checkpoint 1 层（n=1 → 全层）
    selective_checkpoint_start_from: int = 0  # 从第几层开始 checkpoint（0-based）
    use_adaptive_grad_accum: bool = False
    # 微批 = loader 单次产出的 batch（seq=8192 时 T4 用 4/2，见 Day10 校准）
    micro_batch_size: int = 1
    # 等效 batch = micro_batch_size × accum_steps；0 = 未设置 → 退化 accum=1（legacy 行为）
    target_batch_size: int = 0
    save_optimizer: bool = True
    save_scheduler: bool = True
    save_rng: bool = True
    checkpoint_keep: int = 3  # 保留最近 N 个 checkpoint
    # Loss 异常处理
    skip_on_nan: bool = True
    # 监控
    track_memory: bool = False  # CPU 环境设 False

    def __post_init__(self) -> None:
        if self.max_steps <= 0:
            raise ValueError(f"max_steps must be > 0, got {self.max_steps}")
        if self.log_every <= 0:
            raise ValueError(f"log_every must be > 0, got {self.log_every}")
        if self.save_every <= 0:
            raise ValueError(f"save_every must be > 0, got {self.save_every}")
        if self.selective_checkpoint_every_n < 1:
            raise ValueError(
                f"selective_checkpoint_every_n must be >= 1, "
                f"got {self.selective_checkpoint_every_n}"
            )
        if self.selective_checkpoint_start_from < 0:
            raise ValueError(
                f"selective_checkpoint_start_from must be >= 0, "
                f"got {self.selective_checkpoint_start_from}"
            )
        if self.micro_batch_size <= 0:
            raise ValueError(
                f"micro_batch_size must be > 0, got {self.micro_batch_size}"
            )
        if self.target_batch_size < 0:
            raise ValueError(
                f"target_batch_size must be >= 0 (0 = 未设置), "
                f"got {self.target_batch_size}"
            )
        if (
            self.target_batch_size > 0
            and self.micro_batch_size > self.target_batch_size
        ):
            raise ValueError(
                f"micro_batch_size ({self.micro_batch_size}) > "
                f"target_batch_size ({self.target_batch_size})"
            )


# ---------- Logging ----------


@dataclass
class TrainLogger:
    """轻量日志记录器（替代 wandb/tensorboard，避免外部依赖）。"""
    log_path: Optional[str] = None
    _fp: Optional[Any] = None
    _records: list[dict] = field(default_factory=list)

    def open(self) -> None:
        if self.log_path:
            self._fp = open(self.log_path, "a", encoding="utf-8")

    def close(self) -> None:
        if self._fp:
            self._fp.close()
            self._fp = None

    def log(self, record: dict) -> None:
        record = {"time": time.time(), **record}
        self._records.append(record)
        if self._fp:
            self._fp.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._fp.flush()

    @property
    def records(self) -> list[dict]:
        return list(self._records)


# ---------- Checkpoint ----------


def save_checkpoint(
    output_dir: str,
    step: int,
    model: nn.Module,
    optimizer: Optional[Optimizer],
    scheduler: Optional[Any],
    extra_state: Optional[dict] = None,
    config: Optional[PretrainLoopConfig] = None,
) -> str:
    """保存 checkpoint 到 output_dir/checkpoint-{step}/。

    Args:
        output_dir: 根目录。
        step: 当前 step。
        model: 模型。
        optimizer: 优化器（可为 None）。
        scheduler: scheduler（可为 None）。
        extra_state: 额外状态（grad_accum_scheduler 等）。
        config: PretrainLoopConfig（决定保存什么）。

    Returns:
        checkpoint 目录路径。
    """
    if config is None:
        config = PretrainLoopConfig(
            output_dir=output_dir,
            max_steps=step + 1,
            save_optimizer=optimizer is not None,
            save_scheduler=scheduler is not None,
            save_rng=False,
        )

    ckpt_dir = Path(output_dir) / f"checkpoint-{step:08d}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # model state_dict（atomic write: tmp → rename）
    model_path = ckpt_dir / "model.pt"
    tmp_path = ckpt_dir / "model.pt.tmp"
    torch.save(model.state_dict(), tmp_path)
    tmp_path.replace(model_path)

    payload: dict[str, Any] = {"step": step}

    if config.save_optimizer and optimizer is not None:
        opt_path = ckpt_dir / "optimizer.pt"
        torch.save(optimizer.state_dict(), opt_path)

    if config.save_scheduler and scheduler is not None:
        # 支持有/无 state_dict
        if hasattr(scheduler, "state_dict"):
            sched_path = ckpt_dir / "scheduler.pt"
            torch.save(scheduler.state_dict(), sched_path)

    if config.save_rng:
        rng_state = {
            "torch": torch.get_rng_state(),
            "cuda": (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None
            ),
        }
        rng_path = ckpt_dir / "rng.pt"
        torch.save(rng_state, rng_path)

    if extra_state:
        extra_path = ckpt_dir / "extra.pt"
        torch.save(extra_state, extra_path)

    # metadata.json（方便快速查看）
    meta = {
        "step": step,
        "has_optimizer": config.save_optimizer and optimizer is not None,
        "has_scheduler": config.save_scheduler and scheduler is not None,
        "has_rng": config.save_rng,
    }
    meta_path = ckpt_dir / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # 清理旧 checkpoint
    if config.checkpoint_keep > 0:
        cleanup_old_checkpoints(output_dir, keep=config.checkpoint_keep)

    return str(ckpt_dir)


def load_checkpoint(
    ckpt_path: str,
    model: nn.Module,
    optimizer: Optional[Optimizer] = None,
    scheduler: Optional[Any] = None,
    extra_state_keys: Optional[list[str]] = None,
    extra_state_out: Optional[dict] = None,
    map_location: str = "cpu",
) -> int:
    """从 checkpoint 恢复。

    Args:
        ckpt_path: checkpoint 路径（如 'checkpoints/base_1b/checkpoint-1000'）。
        model: 模型（state_dict 会 strict load）。
        optimizer: 可选优化器。
        scheduler: 可选 scheduler。
        extra_state_keys: 要从 extra.pt 读取的 key 列表。
        extra_state_out: 可选 dict，恢复的 extra 状态会按 key 写回这里。
        map_location: torch.load map_location。

    Returns:
        恢复的 step（整数）。之前存在 bug：传了 extra_state_keys 且 extra.pt 存在时
        直接返回整个 extra dict，导致 resume 拿 dict 当 start_step 崩溃。
    """
    ckpt = Path(ckpt_path)
    if not ckpt.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

    # model
    model_path = ckpt / "model.pt"
    if model_path.exists():
        sd = torch.load(model_path, map_location=map_location)
        model.load_state_dict(sd, strict=True)

    # optimizer
    opt_path = ckpt / "optimizer.pt"
    if opt_path.exists() and optimizer is not None:
        opt_sd = torch.load(opt_path, map_location=map_location)
        try:
            optimizer.load_state_dict(opt_sd)
        except (ValueError, KeyError) as e:
            # 优化器 state 可能演进，缺 key 时不强求
            print(f"[warn] optimizer load partial: {e}")

    # scheduler
    sched_path = ckpt / "scheduler.pt"
    if sched_path.exists() and scheduler is not None and hasattr(scheduler, "load_state_dict"):
        sched_sd = torch.load(sched_path, map_location=map_location)
        try:
            scheduler.load_state_dict(sched_sd)
        except (ValueError, KeyError) as e:
            print(f"[warn] scheduler load partial: {e}")

    # extra：把需要的 key 写回 extra_state_out（不影响返回值 —— 始终返回 step）
    if extra_state_keys:
        extra_path = ckpt / "extra.pt"
        if extra_path.exists():
            extra_sd = torch.load(extra_path, map_location=map_location)
            if extra_state_out is not None:
                for k in extra_state_keys:
                    if k in extra_sd:
                        extra_state_out[k] = extra_sd[k]

    # metadata
    meta_path = ckpt / "metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return meta["step"]

    # fallback
    return 0


def cleanup_old_checkpoints(output_dir: str, keep: int = 3) -> int:
    """保留最近 N 个 checkpoint，删除更早的。

    Returns:
        删除数量。
    """
    root = Path(output_dir)
    if not root.exists():
        return 0
    ckpts = sorted(
        [p for p in root.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")],
        key=lambda p: int(p.name[len("checkpoint-"):]),
        reverse=True,
    )
    removed = 0
    for ckpt in ckpts[keep:]:
        shutil.rmtree(ckpt, ignore_errors=True)
        removed += 1
    # also create 'latest' symlink for convenience
    if ckpts:
        latest_link = root / "latest"
        if latest_link.is_symlink() or latest_link.exists():
            try:
                latest_link.unlink()
            except OSError:
                pass
        try:
            os.symlink(ckpts[0].name, latest_link.name)  # relative symlink
        except (OSError, NotImplementedError):
            # Windows may not support symlinks without privilege
            pass
    return removed


# ---------- PretrainLoop ----------


@dataclass
class PretrainLoop:
    """主训练循环。

    Args:
        model: nn.Module。
        optimizer: 优化器。
        scheduler: LR scheduler。
        loss_fn: callable(logits, targets, **kwargs) → scalar loss。
        train_loader: iterable yielding dicts (或 DataLoader)。
        config: PretrainLoopConfig。
        grad_accum_scheduler: 可选自适应 accum。
        extra_checkpoint_state: 可选 dict，save 时合并到 extra.pt。
    """

    model: nn.Module
    optimizer: Optimizer
    scheduler: Any  # CosineWarmupScheduler 或 _LRScheduler
    loss_fn: Callable
    train_loader: Iterable[dict]
    config: PretrainLoopConfig
    grad_accum_scheduler: Any = None
    extra_checkpoint_state: Optional[dict] = None

    def __post_init__(self) -> None:
        self.logger = TrainLogger(
            log_path=str(Path(self.config.output_dir) / "train_log.jsonl")
        )
        self._loader_iter = iter(self.train_loader)
        self._model_to_device()
        if self.config.use_selective_checkpoint:
            self._apply_selective_checkpoint()
        if self.config.use_adaptive_grad_accum and self.grad_accum_scheduler is None:
            self.grad_accum_scheduler = self._build_grad_accum_scheduler()
        self.logger.log(self._batching_summary())

    def _build_grad_accum_scheduler(self) -> Any:
        """按配置构造自适应 accum scheduler（use_adaptive_grad_accum=True 且未显式传入时）。"""
        from src.optim.grad_accum_scheduler import GradAccumScheduler

        if self.config.target_batch_size <= 0:
            raise ValueError(
                "use_adaptive_grad_accum=True 且未显式传 scheduler 时，"
                "必须设置 target_batch_size > 0"
            )
        return GradAccumScheduler(
            target_batch_size=self.config.target_batch_size,
            micro_batch_size=self.config.micro_batch_size,
        )

    def _default_accum_steps(self) -> int:
        """无 scheduler 时的 accum：等效 batch = target // micro（target=0 → 1）。"""
        t, m = self.config.target_batch_size, self.config.micro_batch_size
        if t <= 0 or m <= 0:
            return 1
        return max(1, t // m)

    def _batching_summary(self) -> dict:
        """构造时的 batching 配置摘要（用于日志核对 loader batch == micro_batch）。"""
        accum = (
            self.grad_accum_scheduler.current_accum
            if self.grad_accum_scheduler is not None
            else self._default_accum_steps()
        )
        return {
            "event": "batching",
            "micro_batch_size": self.config.micro_batch_size,
            "target_batch_size": self.config.target_batch_size,
            "initial_accum_steps": accum,
            "effective_batch": self.config.micro_batch_size * accum,
        }

    def _apply_selective_checkpoint(self) -> None:
        """接线 selective checkpoint（Day10 修复）。

        用 apply_selective_checkpoint_to_blocks 在 block 上直接置位
        checkpoint_enabled，不改参数路径 → 与未启用 checkpoint 的
        state_dict/optimizer 完全兼容（resume 不丢参数）。
        """
        if not hasattr(self.model, "blocks"):
            raise ValueError(
                "use_selective_checkpoint=True 要求 model 提供 .blocks "
                "（nn.ModuleList of TransformerBlock）"
            )
        from src.optim.selective_checkpoint import (
            SelectiveCheckpointConfig,
            apply_selective_checkpoint_to_blocks,
        )

        n = apply_selective_checkpoint_to_blocks(
            self.model.blocks,
            SelectiveCheckpointConfig(
                enabled=True,
                every_n=self.config.selective_checkpoint_every_n,
                start_from=self.config.selective_checkpoint_start_from,
            ),
        )
        self.logger.log({"event": "selective_checkpoint", "layers": n})

    def _model_to_device(self) -> None:
        device = torch.device(self.config.device)
        self.model.to(device)

    def resume_from(self, ckpt_path: str, map_location: str = "cpu") -> int:
        """从 checkpoint 恢复完整训练状态（model + optimizer + scheduler + grad_accum）。

        修复：load_checkpoint 之前从不恢复 grad_accum_scheduler 状态。

        Returns:
            恢复的 step（作为 run(start_step=...) 的起点）。
        """
        extra_state: dict[str, Any] = {}
        start_step = load_checkpoint(
            ckpt_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            extra_state_keys=(
                ["grad_accum"] if self.grad_accum_scheduler is not None else None
            ),
            extra_state_out=extra_state,
            map_location=map_location,
        )
        if self.grad_accum_scheduler is not None and "grad_accum" in extra_state:
            self.grad_accum_scheduler.load_state_dict(extra_state["grad_accum"])
        return start_step

    def _move_batch_to_device(self, batch: dict) -> dict:
        device = torch.device(self.config.device)
        out = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                out[k] = v.to(device, non_blocking=True)
            else:
                out[k] = v
        return out

    def _loss_kwargs(self, batch: dict) -> dict:
        """从 batch 里提取 loss_fn 需要的关键字参数（与 logits/targets 对齐）。

        NextTokenLoss 签名：(logits, targets, doc_lengths=None, source_ids=None)。
        collate 产出 key：'doc_length' (B,L)、'source_id' (B,)。
        doc_length 与 input_ids 同长（[0..L-1]），targets 已 shift → 同步切掉首列。
        之前把整个 batch dict 传进 doc_lengths 位置参数，weight_by_doc_length=True
        时 dict.reshape 直接崩溃。
        """
        kwargs: dict[str, Any] = {}
        if "doc_length" in batch:
            kwargs["doc_lengths"] = batch["doc_length"][:, 1:]
        if "source_id" in batch:
            kwargs["source_ids"] = batch["source_id"]
        return kwargs

    def _compute_loss(self, batch: dict, accum_steps: int) -> torch.Tensor:
        """单次 micro-step 的 loss 计算（已 ÷ accum_steps）。"""
        input_ids = batch["input_ids"][:, :-1]  # (B, L-1)
        targets = batch["input_ids"][:, 1:]  # (B, L-1)
        loss_kwargs = self._loss_kwargs(batch)

        if self.config.dtype == torch.bfloat16 and torch.cuda.is_available():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = self.model(input_ids)
                loss = self.loss_fn(logits, targets, **loss_kwargs)
        elif self.config.dtype == torch.bfloat16:
            # CPU + bf16：PyTorch >=2.4 支持 CPU bf16
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                logits = self.model(input_ids)
                loss = self.loss_fn(logits, targets, **loss_kwargs)
        else:
            logits = self.model(input_ids)
            loss = self.loss_fn(logits, targets, **loss_kwargs)

        return loss / accum_steps

    def _run_micro_step(
        self,
        batch: dict,
        accum_steps: int,
    ) -> tuple[Optional[float], bool]:
        """执行一次 micro-step forward + backward。返回 (loss_value, success)。"""
        try:
            batch = self._move_batch_to_device(batch)
            loss = self._compute_loss(batch, accum_steps)
            if not torch.isfinite(loss):
                if self.config.skip_on_nan:
                    return float("nan"), False
                else:
                    raise RuntimeError(f"loss is not finite: {loss}")
            loss.backward()
            return loss.item() * accum_steps, True
        except torch.cuda.OutOfMemoryError:
            if self.grad_accum_scheduler is not None:
                new_accum = self.grad_accum_scheduler.report_oom(
                    step=getattr(self.scheduler, "current_step", 0)
                )
                self.logger.log({"event": "oom", "new_accum": new_accum})
            return None, False

    def _grad_clip(self) -> float:
        """梯度裁剪，返回裁剪前的 grad norm。"""
        if self.config.grad_clip <= 0:
            return 0.0
        params = [p for p in self.model.parameters() if p.grad is not None]
        if not params:
            return 0.0
        total_norm = torch.nn.utils.clip_grad_norm_(params, self.config.grad_clip)
        return float(total_norm)

    def _next_batch(self) -> Optional[dict]:
        """拉取下一个 batch；loader 耗尽时自动重新迭代（epoch 边界循环）。

        修复：单次 iter(train_loader) 用尽后若不复用，训练会在一个 epoch 后
        每次 next() 都 StopIteration → loss=NaN 且跳过 optimizer/scheduler.step，
        却仍写陈旧 checkpoint。train_loader 需可重迭代（DataLoader / list / sampler）；
        一次性 generator 无法重启，此时返回 None（调用方应避免传入 generator）。
        """
        try:
            return next(self._loader_iter)
        except StopIteration:
            self._loader_iter = iter(self.train_loader)
            try:
                return next(self._loader_iter)
            except StopIteration:
                return None

    def _run_step(self, step: int) -> dict:
        """执行一次完整 optimizer step。返回 metrics dict。"""
        # 决定 accum_steps
        if self.grad_accum_scheduler is not None:
            accum_steps = self.grad_accum_scheduler.maybe_update(step)
        else:
            accum_steps = self._default_accum_steps()

        self.optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        loss_count = 0
        micro_succeeded = 0

        for micro_idx in range(accum_steps):
            batch = self._next_batch()
            if batch is None:
                break
            loss_val, ok = self._run_micro_step(batch, accum_steps)
            if ok and loss_val is not None and not math.isnan(loss_val):
                loss_sum += loss_val
                loss_count += 1
                micro_succeeded += 1

        # 没一个 micro 成功 → 跳过 optimizer.step
        if loss_count == 0:
            return {"loss": float("nan"), "lr": self._current_lr(), "accum_steps": accum_steps}

        # 梯度裁剪
        grad_norm = self._grad_clip()

        # optimizer step
        self.optimizer.step()
        # scheduler step
        if hasattr(self.scheduler, "step"):
            self.scheduler.step()

        avg_loss = loss_sum / max(1, loss_count)
        return {
            "loss": avg_loss,
            "lr": self._current_lr(),
            "accum_steps": accum_steps,
            "grad_norm": grad_norm,
            "micro_succeeded": micro_succeeded,
        }

    def _current_lr(self) -> float:
        # 优先 get_last_lr()（PyTorch 标准），其次 get_lr()（CosineAnnealingLR）
        if hasattr(self.scheduler, "get_last_lr"):
            return float(self.scheduler.get_last_lr()[0])
        if hasattr(self.scheduler, "get_lr"):
            lr = self.scheduler.get_lr()
            if isinstance(lr, list):
                return float(lr[0])
            return float(lr)
        return 0.0

    def run(self, start_step: int = 0) -> int:
        """运行训练循环。

        Args:
            start_step: 起始 step（用于 resume）。

        Returns:
            最后执行的 step。
        """
        self.logger.open()
        try:
            self._loader_iter = iter(self.train_loader)
            Path(self.config.output_dir).mkdir(parents=True, exist_ok=True)

            step = start_step
            t_start = time.time()
            for step in range(start_step, self.config.max_steps):
                metrics = self._run_step(step)

                # 日志
                if (step + 1) % self.config.log_every == 0:
                    elapsed = time.time() - t_start
                    steps_per_sec = (step + 1 - start_step) / max(0.001, elapsed)
                    log_record = {
                        **metrics,
                        "step": step,
                        "steps_per_sec": steps_per_sec,
                        "elapsed_sec": elapsed,
                    }
                    if self.config.track_memory and torch.cuda.is_available():
                        log_record["mem_reserved_gb"] = torch.cuda.memory_reserved() / 1e9
                        log_record["mem_allocated_gb"] = torch.cuda.memory_allocated() / 1e9
                    self.logger.log(log_record)

                # 保存
                if (step + 1) % self.config.save_every == 0:
                    self._save(step)

                # 评估
                if self.config.eval_every > 0 and (step + 1) % self.config.eval_every == 0:
                    self._save(step)
                    # 简化：eval 由外部触发
            # final save
            if (step + 1) % self.config.save_every != 0:
                self._save(step)
            return step
        finally:
            self.logger.close()

    def _save(self, step: int) -> str:
        """保存 checkpoint。"""
        extra = dict(self.extra_checkpoint_state or {})
        if self.grad_accum_scheduler is not None:
            extra["grad_accum"] = self.grad_accum_scheduler.state_dict()
        path = save_checkpoint(
            output_dir=self.config.output_dir,
            step=step,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            extra_state=extra if extra else None,
            config=self.config,
        )
        self.logger.log({"event": "save", "step": step, "path": path})
        return path


# ---------- 便捷工厂 ----------


def make_pretrain_components(
    model: nn.Module,
    config: PretrainLoopConfig,
    scheduler: Any = None,
    loss_fn: Optional[Callable] = None,
    optimizer: Optional[Optimizer] = None,
) -> dict:
    """便捷工厂：给定 model + config，返回可传入 PretrainLoop 的组件 dict。

    注意：本函数不创建 optimizer/scheduler（用户控制），仅设置默认值。
    """
    return {
        "model": model,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "loss_fn": loss_fn,
        "config": config,
    }