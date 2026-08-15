"""Day3 完整预处理流水线 —— CLI 入口。

用法：
    # 端到端小规模测试（10K docs）
    python -m tools.preprocess --source fineweb_edu --max_docs 10000 \\
        --tokenizer_path checkpoints/tokenizer/tokenizer.json \\
        --output_dir /tmp/jint_test

    # 生产规模（实际跑要走 Colab + Drive）
    python -m tools.preprocess --source fineweb_edu --max_tokens 48000000000 \\
        --tokenizer_path checkpoints/tokenizer/tokenizer.json \\
        --output_dir /content/drive/MyDrive/jint/tokenized

流水线：
    download → quality filter → dedup → tokenize → pack → save

每步都可独立配置；不强制全跑。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.data.dedup import Deduper
from src.data.packing import pack_tokens_to_file
from src.data.quality import (
    DEFAULT_SCORE_THRESHOLD,
    MAX_CHARS,
    MIN_CHARS,
    LanguageID,
    QualityFilter,
)
from src.data.sources import (
    CHINESE_FINEWEB_EDU,
    FINEWEB_EDU,
    WIKITEXT_103,
    DataSource,
    drive_tokenized_path,
)
from src.data.tokenize_batch import tokenize_batch


# ---------- 源 registry ----------


SOURCES: dict[str, DataSource] = {
    "fineweb_edu": FINEWEB_EDU,
    "chinese_fineweb_edu": CHINESE_FINEWEB_EDU,
    "wikitext_103": WIKITEXT_103,
}


def read_jsonl(path: Path):
    """读取 JSONL 文件，逐行 yield 文本（兼容 download_data.py 输出）。"""
    import json
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            yield json.loads(line)


def pipeline_one_source(
    source: DataSource,
    raw_jsonl_path: Path,
    output_bin: Path,
    tokenizer_path: Path,
    seq_len: int = 8192,
    do_dedup: bool = True,
    do_quality: bool = True,
    score_threshold: float | None = None,
    num_workers: int = 4,
) -> dict:
    """跑单 source 完整流水线：读 raw.jsonl → quality → dedup → tokenize → pack → save。"""
    if score_threshold is None:
        score_threshold = source.default_score_threshold

    # 1. 读 raw jsonl + quality filter
    if do_quality:
        qf = QualityFilter(
            score_threshold=score_threshold,
            min_chars=MIN_CHARS,
            max_chars=MAX_CHARS,
            lid=LanguageID(expected_lang=source.expected_lang),
        )
    else:
        qf = None

    def text_iter():
        for line in read_jsonl(raw_jsonl_path):
            text = line if isinstance(line, str) else line.get("text", "")
            if qf is not None and not qf.keep_one(text, score=None):
                continue
            yield text

    # 2. dedup
    if do_dedup:
        from src.data.dedup import dedup_stream

        dedup_iter = dedup_stream(text_iter(), threshold=0.7)
    else:
        dedup_iter = text_iter()

    # 3. tokenize + pack（pack 内部逐 doc 加 EOS）
    stats = pack_tokens_to_file(
        token_iter=tokenize_batch(
            dedup_iter,
            tokenizer_path=str(tokenizer_path),
            num_workers=num_workers,
        ),
        output_path=output_bin,
        seq_len=seq_len,
        eos_token_id=32000,
        source_name=source.drive_subdir.replace("raw/", ""),
    )
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Day3 完整数据预处理流水线")
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        choices=list(SOURCES.keys()),
    )
    parser.add_argument(
        "--raw_jsonl",
        type=str,
        required=True,
        help="download_data.py 产出的 raw.jsonl 路径",
    )
    parser.add_argument(
        "--tokenizer_path",
        type=str,
        required=True,
        help="Day2 产出的 tokenizer.json 路径",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="输出目录；默认 = Google Drive drive_tokenized_path(source) 的 parent",
    )
    parser.add_argument(
        "--output_filename",
        type=str,
        default="tokens.npy",
        help="输出文件名（默认 tokens.npy）",
    )
    parser.add_argument("--seq_len", type=int, default=8192)
    parser.add_argument("--no_dedup", action="store_true", help="跳过 MinHash dedup")
    parser.add_argument("--no_quality", action="store_true", help="跳过 quality 过滤")
    parser.add_argument("--score_threshold", type=float, default=None)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    source = SOURCES[args.source]

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(drive_tokenized_path(source)).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    output_bin = output_dir / args.output_filename

    print(f"[preprocess] source={args.source}")
    print(f"[preprocess] raw_jsonl={args.raw_jsonl}")
    print(f"[preprocess] tokenizer={args.tokenizer_path}")
    print(f"[preprocess] output={output_bin}")
    print(
        f"[preprocess] seq_len={args.seq_len} | dedup={not args.no_dedup} | "
        f"quality={not args.no_quality} | score_threshold={args.score_threshold}"
    )

    stats = pipeline_one_source(
        source=source,
        raw_jsonl_path=Path(args.raw_jsonl),
        output_bin=output_bin,
        tokenizer_path=Path(args.tokenizer_path),
        seq_len=args.seq_len,
        do_dedup=not args.no_dedup,
        do_quality=not args.no_quality,
        score_threshold=args.score_threshold,
        num_workers=args.num_workers,
    )

    print(
        f"[preprocess] 完成：{stats['n_sequences']:,} seq × {stats['seq_len']} "
        f"= {stats['n_tokens']:,} tokens → {stats['output_path']}"
    )

    # 写汇总 meta
    summary_path = output_dir / "preprocess_summary.json"
    summary = {
        "source": args.source,
        "n_sequences": stats["n_sequences"],
        "n_tokens": stats["n_tokens"],
        "n_docs": stats["n_docs"],
        "seq_len": stats["seq_len"],
        "raw_jsonl": args.raw_jsonl,
        "tokenizer_path": args.tokenizer_path,
        "output_bin": str(output_bin),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[preprocess] summary → {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())