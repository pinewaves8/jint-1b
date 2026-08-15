"""Day3 数据流水线辅助 —— 训练 BPE tokenizer。

用法：
    python -m tools.train_tokenizer --corpus data/raw/raw.jsonl --out data/tokenizer
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tokenizer.bpe import BPETokenizer


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=str, required=True,
                        help="训练语料路径（utf-8 文本/jsonl）")
    parser.add_argument("--out", type=str, default="data/tokenizer",
                        help="输出目录（默认 data/tokenizer）")
    parser.add_argument("--vocab-size", type=int, default=32000,
                        help="BPE vocab 目标大小（不含 special tokens，最终 +6 = 32006）")
    parser.add_argument("--no-verbose", action="store_true")
    args = parser.parse_args()

    corpus_path = Path(args.corpus)
    if not corpus_path.exists():
        print(f"ERROR: corpus not found: {corpus_path}", file=sys.stderr)
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / "tokenizer.json"

    print(f"[tokenizer] corpus={corpus_path} vocab_size={args.vocab_size}")
    print(f"[tokenizer] output={save_path}")

    tok = BPETokenizer()
    t0 = time.time()
    tok.train(str(corpus_path), vocab_size=args.vocab_size, verbose=not args.no_verbose)
    elapsed = time.time() - t0

    print(f"\n[tokenizer] 训练完成 in {elapsed:.1f}s, vocab={tok.vocab_size}")
    tok.save(save_path)
    print(f"[tokenizer] saved → {save_path}")

    # smoke test
    test = "The quick brown fox jumps over the lazy dog."
    ids = tok.encode(test)
    decoded = tok.decode(ids)
    print(f"[tokenizer] smoke: {test!r}")
    print(f"           → {ids}")
    print(f"           → {decoded!r}")
    if decoded.strip() != test.strip():
        print(f"[tokenizer] WARN: decode mismatch, expected roundtrip")
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())