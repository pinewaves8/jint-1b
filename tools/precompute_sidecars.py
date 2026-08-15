"""Pre-compute sidecar files for packed .bin —— Day4 Step 1。

为 packed .bin 生成两个 sidecar（用于 source 标签 + doc-length 加权 loss）：

1. **`.src.npy`** — shape `(N,)` uint8，每行的 source_id
   - 例：fineweb_edu=0, chinese_fineweb_edu=1, wikitext_103=2
   - 由 precompute_source_labels() 生成

2. **`.doc.npy`** — shape `(N, seq_len)` float32，每个 token 所属 doc 的长度
   - 扫描 EOS（默认 32000），每段 token 标上当前 doc 累计 token 数
   - 由 precompute_doc_lengths() 生成

CLI 用法：
    # 同时生成两个 sidecar
    python -m tools.precompute_sidecars --bin tokenized/fineweb_edu.bin --source 0

    # 只生成 doc_lengths
    python -m tools.precompute_sidecars --bin tokenized/mixed.bin --doc_only

    # 只生成 source_labels
    python -m tools.precompute_sidecars --bin tokenized/mixed.bin --src_only --source 0

设计：
- 用 numpy memmap 读 bin（120 GB 也能零拷贝读）
- doc_lengths 增量写：每行算完即 np.save，不累积到内存
- 文档边界 = EOS（id=32000，由 packing.py Packer.eos_token_id 决定）
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np


DEFAULT_EOS_TOKEN_ID = 32000  # 与 src/data/packing.py:DEFAULT_EOS_TOKEN_ID 对齐


def precompute_doc_lengths(
    bin_path: str | Path,
    eos_id: int = DEFAULT_EOS_TOKEN_ID,
    out_path: str | Path | None = None,
) -> Path:
    """扫描 packed .bin，对每个 token 标上 doc 长度。

    Args:
        bin_path: packed .bin 路径，shape (N, seq_len) uint16
        eos_id: doc 边界 token id（默认 32000 = <|end_of_text|>）
        out_path: 输出 .npy 路径；默认 = bin_path.with_suffix(".doc.npy")

    Returns:
        out_path (Path)

    实现：
        - 加载 mmap，逐行扫描（不复制到内存）
        - 每行维护 cur_len 计数器，遇到 EOS 归零
        - 写入 (N, seq_len) float32（doc_length 值即可，无需归一化，loss 层做）
    """
    bin_path = Path(bin_path)
    out_path = Path(out_path) if out_path else bin_path.with_suffix(".doc.npy")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arr = np.load(bin_path, mmap_mode="r")
    N, L = arr.shape
    if arr.dtype != np.uint16:
        raise ValueError(f"bin 应为 uint16，got {arr.dtype}")

    # 全量写（50K 行 × 8192 = 400M float32 = 1.6 GB，可接受；如需流式可改 memmap 写）
    doc = np.zeros((N, L), dtype=np.float32)

    print(f"[sidecar] bin={bin_path} N={N:,} L={L:,}")
    t0 = time.time()
    for i in range(N):
        row = arr[i]
        cur_len = 0
        # 纯 Python 循环比 numpy.where 快（避免大数组临时分配）
        for j in range(L):
            cur_len += 1
            doc[i, j] = cur_len
            if row[j] == eos_id:
                cur_len = 0
        if (i + 1) % 10000 == 0:
            elapsed = time.time() - t0
            eta = elapsed / (i + 1) * (N - i - 1)
            print(f"[sidecar] {i+1:,}/{N:,} ({elapsed:.0f}s, ETA {eta:.0f}s)")

    np.save(out_path, doc)
    print(f"[sidecar] doc_lengths -> {out_path} ({time.time()-t0:.1f}s)")
    return out_path


def precompute_source_labels(
    bin_path: str | Path,
    source_id: int,
    out_path: str | Path | None = None,
) -> Path:
    """把 source_id 写入 .src.npy（每行一个 uint8）。

    Args:
        bin_path: packed .bin 路径（只需 shape[0] = N）
        source_id: 该 bin 对应的 source 整数 id（0=fineweb, 1=chinese, ...）
        out_path: 输出路径；默认 = bin_path.with_suffix(".src.npy")

    Returns:
        out_path (Path)
    """
    if not (0 <= source_id <= 255):
        raise ValueError(f"source_id must be in [0, 255] for uint8, got {source_id}")

    bin_path = Path(bin_path)
    out_path = Path(out_path) if out_path else bin_path.with_suffix(".src.npy")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arr = np.load(bin_path, mmap_mode="r")
    N = arr.shape[0]

    src = np.full(N, source_id, dtype=np.uint8)
    np.save(out_path, src)
    print(f"[sidecar] source_labels (id={source_id}) -> {out_path} (N={N:,})")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="为 packed .bin 生成 doc_lengths / source_labels sidecar"
    )
    parser.add_argument("--bin", type=str, required=True, help="packed .bin 路径")
    parser.add_argument(
        "--source",
        type=int,
        default=0,
        help="source_id（0=fineweb, 1=chinese, 2=wikitext, ...）",
    )
    parser.add_argument("--eos_id", type=int, default=DEFAULT_EOS_TOKEN_ID)
    parser.add_argument("--doc_out", type=str, default=None, help=".doc.npy 输出路径")
    parser.add_argument("--src_out", type=str, default=None, help=".src.npy 输出路径")
    parser.add_argument(
        "--doc_only",
        action="store_true",
        help="只生成 .doc.npy（不生成 .src.npy）",
    )
    parser.add_argument(
        "--src_only",
        action="store_true",
        help="只生成 .src.npy（不生成 .doc.npy）",
    )
    args = parser.parse_args()

    bin_path = Path(args.bin)
    if not bin_path.exists():
        print(f"FAIL: {bin_path} not found")
        return 1

    if not args.src_only:
        precompute_doc_lengths(bin_path, eos_id=args.eos_id, out_path=args.doc_out)
    if not args.doc_only:
        precompute_source_labels(bin_path, source_id=args.source, out_path=args.src_out)

    return 0


if __name__ == "__main__":
    sys.exit(main())