"""Day10 显存估算 CLI —— 5 步消融预测（vs T4 16G）。

## 用法

```bash
# 默认 1B config, batch=8, seq=8192, vs T4 16G
python -m tools.estimate_memory

# 自定义 batch / seq
python -m tools.estimate_memory --batch-size 4 --seq-len 4096

# 从 configs/base_1b.json 加载
python -m tools.estimate_memory --config configs/base_1b.json

# 改 GPU 预算（默认 16 = T4）
python -m tools.estimate_memory --gpu-budget 24

# 导出 JSON
python -m tools.estimate_memory --json out.json

# 单步详情（verbose）
python -m tools.estimate_memory --step full_combo -v
```

## 输出

每步一行 ASCII 表：
```
Step                | Params | Grads | Opt  | Activ | KV   | OH   | Total | vs T4 16G
baseline (GQA fp32) |  3.72  |  3.72 | 7.44 | 25.00 | 0.40 | 1.50 | 41.78 | OVERFLOW
...
```

## Reference
- src/eval/memory_estimator.py（核心公式）
- tools/gpu_monitor.py（实测对照端，Day10 Colab 实跑时使用）
- CLAUDE.md Day10 任务
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 让 `python -m tools.estimate_memory` 能找到 src 包
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.memory_estimator import (
    DEFAULT_ABLATION_STEPS,
    MemoryEstimator,
    TrainingOverrides,
)
from src.model.transformer import Base1BConfig


# ===== 输出格式化 =====


def _format_row(name: str, bd, gpu_budget: float) -> str:
    """格式化单步消融结果。"""
    status = "FITS" if bd.fits_in(gpu_budget) else "OVERFLOW"
    cells = [f"{name:<24}"]
    for c in bd.components:
        cells.append(f"{c.human_gb:>6.2f}")
    cells.append(f"{bd.total_gb:>6.2f}")
    cells.append(status)
    return " | ".join(cells)


def _print_table(steps_results: list[tuple[str, object]], gpu_budget: float) -> None:
    """打印 ASCII 表格。"""
    header = (
        f"{'Step':<24} | {'Params':>6} | {'Grads':>6} | "
        f"{'Opt':>6} | {'Activ':>6} | {'KV':>6} | {'OH':>6} | "
        f"{'Total':>6} | vs {gpu_budget:.0f}G"
    )
    sep = "-" * len(header)
    print(header)
    print(sep)
    for name, bd in steps_results:
        print(_format_row(name, bd, gpu_budget))
    print(sep)


def _print_verbose(name: str, bd, gpu_budget: float) -> None:
    """打印单步详情。"""
    print(f"\n=== {name} ===")
    print(f"Total: {bd.total_gb:.2f} GB (headroom: {bd.headroom_gb(gpu_budget):+.2f} GB)")
    for c in bd.components:
        pct = c.bytes / bd.total_bytes * 100 if bd.total_bytes else 0
        print(f"  {c.name:<18} {c.human_gb:>7.3f} GB  ({pct:>5.1f}%)")
    print("  config:")
    for k, v in bd.config_summary.items():
        print(f"    {k}: {v}")


# ===== 加载 config =====


def _load_config(path: str | None) -> Base1BConfig:
    if path is None:
        return Base1BConfig()
    return Base1BConfig.from_json(path)


# ===== 主入口 =====


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Day10 显存估算 CLI（5 步消融预测 vs T4 16G）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Base1BConfig JSON 路径（默认：内置 CLAUDE.md 锁定配置）",
    )
    parser.add_argument(
        "--batch-size", type=int, default=8,
        help="训练 batch size（CLAUDE.md 锁定 8）",
    )
    parser.add_argument(
        "--seq-len", type=int, default=8192,
        help="序列长度（CLAUDE.md 锁定 8192）",
    )
    parser.add_argument(
        "--gpu-budget", type=float, default=16.0,
        help="GPU 显存预算 GB（默认 16 = Colab T4）",
    )
    parser.add_argument(
        "--json", type=str, default=None,
        help="导出 JSON 到此路径",
    )
    parser.add_argument(
        "--step", type=str, default=None,
        choices=[s.name for s in DEFAULT_ABLATION_STEPS] + ["all"],
        help="只跑指定消融步（默认 all）",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="显示单步详情",
    )
    args = parser.parse_args(argv)

    config = _load_config(args.config)
    overrides = TrainingOverrides(batch_size=args.batch_size, seq_len=args.seq_len)

    # 选步
    if args.step and args.step != "all":
        steps = [s for s in DEFAULT_ABLATION_STEPS if s.name == args.step]
        if not steps:
            print(f"ERROR: unknown step {args.step}", file=sys.stderr)
            return 1
    else:
        steps = DEFAULT_ABLATION_STEPS

    # 跑 —— 每步根据 attn_type 选 config（GQA → 默认；MLA → 升级）
    results = []
    json_records = []
    for step in steps:
        step_config = config
        if step.attn_type == "mla" and config.attn_type != "mla":
            # 步骤 2-5 自动升级 config 到 MLA
            step_config = Base1BConfig(
                hidden_dim=config.hidden_dim,
                num_layers=config.num_layers,
                num_query_heads=config.num_query_heads,
                num_kv_heads=config.num_kv_heads,
                head_dim=config.head_dim,
                ffn_dim=config.ffn_dim,
                vocab_size=config.vocab_size,
                native_context=config.native_context,
                rope_extrapolation_max=config.rope_extrapolation_max,
                rope_theta=config.rope_theta,
                rms_norm_eps=config.rms_norm_eps,
                tie_word_embeddings=config.tie_word_embeddings,
                bias=config.bias,
                dropout=config.dropout,
                attn_type="mla",
                mla_latent_dim=256,
                mla_dynamic_compression=[(2048, 64), (8192, 128)],
                swa_layer_buckets=[(0, 20, 4096), (20, 26, None)],
            )
        step_overrides = step.to_overrides(
            batch_size=args.batch_size, seq_len=args.seq_len
        )
        est = MemoryEstimator(step_config, step_overrides)
        bd = est.breakdown()
        results.append((step.name, bd))
        json_records.append({
            "name": step.name,
            "description": step.description,
            **bd.to_dict(),
        })

    # 输出
    _print_table(results, args.gpu_budget)
    if args.verbose:
        for name, bd in results:
            _print_verbose(name, bd, args.gpu_budget)

    # JSON 导出
    if args.json:
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config_path": args.config,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "gpu_budget_gb": args.gpu_budget,
            "results": json_records,
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[export] {len(json_records)} ablation steps → {out_path}")

    # 退出码：如有 OVERFLOW 则非零（CI 可用）
    any_overflow = any(not bd.fits_in(args.gpu_budget) for _, bd in results)
    return 0 if (args.step in (None, "all")) else (1 if any_overflow else 0)

    # 退出码：如有 OVERFLOW 则非零（CI 可用）
    any_overflow = any(not bd.fits_in(args.gpu_budget) for _, bd in results)
    return 0 if (args.step in (None, "all")) else (1 if any_overflow else 0)


if __name__ == "__main__":
    raise SystemExit(main())