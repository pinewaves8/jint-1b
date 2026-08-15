"""流式下载数据子集到本地 parquet —— Day3 Step 5。

用法：
    # 探测 config 名（不下载数据）
    python -m tools.download_data --source chinese_fineweb_edu --probe

    # 小样本下载（验证 schema + 镜像）
    python -m tools.download_data --source fineweb_edu --max_docs 1000
    python -m tools.download_data --source wikitext_103 --max_docs 1000

    # 全量下载（生产；走 Drive）
    python -m tools.download_data --source fineweb_edu --max_tokens 48000000000
    python -m tools.download_data --source chinese_fineweb_edu --max_tokens 12000000000

设计：
- 用 datasets.load_dataset(..., streaming=True) 避免一次性加载整个数据集
- 顶部自动设 HF_ENDPOINT=https://hf-mirror.com（国内镜像）
- 开 HF_HUB_ENABLE_HF_TRANSFER=1 加速（Rust 后端）
- 按 token 数（粗估 1 token ≈ 4 chars）停止，避免下载超量
- 输出写到 Google Drive 的 drive_subdir 路径

注意：本工具需要联网下载 HuggingFace 数据集。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# 默认走官方 huggingface.co（实测从国内 Windows 可达，37s 拿首行 schema）
# 注意：hf-mirror.com 镜像的 metadata 查询正常（HTTP 200），但 parquet 文件下载
# 返回 LocalEntryNotFoundError；推断是镜像没完整代理大文件（fineweb-edu ~150 GB）。
# 如需走镜像加速：用户自行 export HF_ENDPOINT=https://hf-mirror.com
# os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")  # 可选：国内加速但 parquet 可能不全

# 国内带宽波动，下载超时拉长到 10 分钟
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "600")
# 关闭 hf_transfer（与镜像冲突；与官方时启用 5-10× 加速）
# os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

from src.data.quality import MIN_CHARS, length_ok
from src.data.sources import (
    CHINESE_FINEWEB_EDU,
    FINEWEB_EDU,
    WIKITEXT_103,
    DataSource,
    drive_raw_path,
)


# ---------- 源 registry ----------


SOURCES: dict[str, DataSource] = {
    "fineweb_edu": FINEWEB_EDU,
    "chinese_fineweb_edu": CHINESE_FINEWEB_EDU,
    "wikitext_103": WIKITEXT_103,
}


def estimate_tokens(text: str) -> int:
    """粗估 token 数（英文 ≈ len / 4，中文 ≈ len / 1.5）。无 tokenizer 时用。

    精度对下载配额足够（误差 < 30%）。
    """
    # 中文 CJK 字符数
    cjk = sum(1 for c in text if "一" <= c <= "鿿")
    non_cjk = len(text) - cjk
    return cjk // 2 + non_cjk // 4


def probe_dataset_config(
    repo_id: str,
    candidate: tuple[str | None, ...] = (
        None, "default", "v2", "V2",
        "sample-10BT", "sample-100BT", "sample-350BT",
        "wikitext-103-raw-v1", "wikitext-103-v1",
    ),
) -> str | None:
    """探测 HF 数据集可用 config。返回第一个能 load 的 config 名，都失败返回 None。

    用途：
    - opencsg/chinese-fineweb-edu V2 的 config 名有歧义（V2 / default 都可能）
    - 在跑全量下载前确认 schema 正确，避免拉半天发现列名错了

    实现：
    1. 先调 HfApi().dataset_info() 读 card_data 列所有候选
    2. 触发一次 load_dataset 失败，从错误消息提取 Available config 列表
    3. 合并 card + error + candidate fallback 后逐个试

    Returns:
        第一个可用的 config 名；None 表示都失败
    """
    # 强制 stdout UTF-8（避免 Windows GBK 编码炸 emoji）
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    from datasets import load_dataset
    from huggingface_hub import HfApi

    # 1. 列所有 config（两种来源：card_data + load_dataset error message）
    configs: list[str | None] = []
    try:
        info = HfApi().dataset_info(repo_id)
        # info.card_data 是 DatasetCardData 对象（dict-like），不是 plain dict
        card = info.card_data
        raw_configs = (card.get("configs", []) if card else []) or []
        for c in raw_configs:
            if isinstance(c, dict):
                name = c.get("name") or c.get("config_name")
                if name:
                    configs.append(name)
            elif isinstance(c, str):
                configs.append(c)
        print(f"[probe] {repo_id} card configs: {configs or '(none listed)'}")
    except Exception as e:
        print(f"[probe] HfApi failed: {str(e).splitlines()[0] if str(e) else e}")

    # 2. 触发一次失败，从 error message 提取 Available config 列表
    #    datasets 在 config 错时会打印 'Available: [...]'
    try:
        load_dataset(repo_id, name=None, split="train", streaming=True)
    except Exception as e:
        msg = str(e)
        if "Available:" in msg:
            try:
                avail_str = msg.split("Available:")[1].split("]")[0] + "]"
                import ast
                avail = ast.literal_eval(avail_str)
                configs.extend(avail)
            except Exception:
                pass

    # 3. 尝试每个候选：card 列出的有限截取（防止 100+ CC-MAIN 子配置拖死 probe）
    fallback = list(candidate)
    raw = [c for c in configs if c] + fallback
    to_try = list(dict.fromkeys(raw))  # 去重保序
    # 限速：最多试 MAX_TRY 个（剩下让用户看 card 自己挑）
    MAX_TRY = 12
    if len(to_try) > MAX_TRY:
        print(f"[probe] candidate list has {len(to_try)} configs, "
              f"truncating to first {MAX_TRY} (prioritize candidate fallback)")
        # fallback 优先（在末尾拼接的）+ 前 MAX_TRY 个
        to_try = to_try[:MAX_TRY]

    OK = "[OK]"
    FAIL = "[FAIL]"
    for cfg in to_try:
        try:
            ds = load_dataset(
                repo_id,
                name=cfg,
                split="train",
                streaming=True,
            )
            first = next(iter(ds))  # 至少拉 1 行
            text_len = len(first.get("text", "")) if isinstance(first, dict) else -1
            print(f"{OK} config={cfg!r} first row text len={text_len}")
            return cfg if cfg else ""  # 空字符串表示「不需要 config（用 default）」
        except Exception as e:
            err = str(e).splitlines()[0] if str(e) else ""
            print(f"{FAIL} config={cfg!r}: {err[:120]}")

    print(f"[probe] all {len(to_try)} configs failed (out of {len(raw)} total)")
    return None


def stream_filtered(
    source: DataSource,
    max_tokens: int = 0,
    score_threshold: float | None = None,
    min_chars: int = MIN_CHARS,
    max_chars: int = 200_000,
):
    """流式拉 source，过滤长度 + 评分，yield 文本。

    Args:
        source: 数据源配置
        max_tokens: 最多产出多少估算 token；0 表示不限
        score_threshold: 评分阈值；None 时用 source.default
        min_chars / max_chars: 长度过滤

    Yields:
        过滤后的文本
    """
    if score_threshold is None:
        score_threshold = source.default_score_threshold

    from datasets import load_dataset

    ds = load_dataset(
        source.hf_path,
        name=source.hf_config,
        split=source.splits[0] if len(source.splits) == 1 else list(source.splits),
        streaming=True,
    )
    # 单 split 传 str（避免被当成多 split 拼接导致 ValueError）；
    # 多 split 传 list（库会自动 concat）

    cumulative = 0
    for example in ds:
        text = example.get(source.text_column, "")
        if not length_ok(text, min_chars, max_chars):
            continue
        if source.score_column is not None:
            score = example.get(source.score_column)
            if score is None or score < score_threshold:
                continue
        yield text
        cumulative += estimate_tokens(text)
        if max_tokens and cumulative >= max_tokens:
            break


def main() -> int:
    parser = argparse.ArgumentParser(description="流式下载 HF 数据子集")
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        choices=list(SOURCES.keys()),
        help="数据源 key",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=0,
        help="最多下载多少估算 token；0 = 不限（生产 48B / 12B）",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="本地输出目录；默认 = Google Drive drive_raw_path(source)",
    )
    parser.add_argument(
        "--score_threshold",
        type=float,
        default=None,
        help="评分阈值；None 时用 source 默认值",
    )
    parser.add_argument(
        "--max_docs",
        type=int,
        default=0,
        help="最多产出多少 doc；0 = 不限",
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="只探测数据集可用 config（不下载实际数据，跑完即退出）",
    )
    args = parser.parse_args()

    source = SOURCES[args.source]

    # probe 模式：只查 config 名，立刻退出
    if args.probe:
        print(f"[probe] repo={source.hf_path}")
        cfg = probe_dataset_config(source.hf_path)
        # cfg is None → 数据集不需要 config（用 default），OK
        # cfg is str → 需要指定 config
        # 返回空字符串/失败时 probe_dataset_config 内部已打印
        if cfg is not None:
            label = cfg if cfg else "(default, no config needed)"
            print(f"[probe] -> recommended config = {label!r}")
            return 0
        print("[probe] FAILED: no working config, check network/mirror")
        return 1

    output_dir = Path(args.output_dir) if args.output_dir else Path(drive_raw_path(source))
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[download] source={args.source} hf={source.hf_path} cfg={source.hf_config}")
    print(f"[download] splits={source.splits} max_tokens={args.max_tokens:,}")
    print(f"[download] output={output_dir}")

    # 流式写到 JSONL（方便下游读；不依赖 parquet 写库）
    out_path = output_dir / "raw.jsonl"
    n_docs = 0
    cumulative_tokens = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for text in stream_filtered(
            source,
            max_tokens=args.max_tokens,
            score_threshold=args.score_threshold,
        ):
            f.write(json.dumps(text, ensure_ascii=False) + "\n")
            n_docs += 1
            cumulative_tokens += estimate_tokens(text)
            if n_docs % 10000 == 0:
                print(
                    f"[download] {n_docs:,} docs, ~{cumulative_tokens:,} tokens"
                )
            if args.max_docs and n_docs >= args.max_docs:
                break

    print(
        f"[download] 完成：{n_docs:,} docs, ~{cumulative_tokens:,} tokens → {out_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())