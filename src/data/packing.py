"""8192-token 序列打包 —— Day3 Step 4。

把流式 token 序列打包成固定长度（8192）矩阵：
- 每个 doc 末尾加 <|endoftext|> (id 32000) 作边界标记
- 凑满 8192 个 token 写入 .bin 一行
- 不完整的尾部丢弃
- 输出 uint16 numpy array（np.save 或 memmap）
- 写 meta.json（总 token 数 / 序列数 / vocab 分布 top-100）

Loss 约定：
- EOS token 包含在 loss 中（与 Llama 2 / GPT-2 预训练一致）
- Day4 实现交叉熵损失时无需特殊处理 EOS；如要 mask，可在 Day4 单独做
- 注意：FIM 数据混入时，<|sql_start|>/<|sql_end|> 不应被 packing 当作 doc 边界
  → 上游 FIM 数据已自带边界标记；packing 只在 EOS 处切 doc
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np


# ---------- 默认参数 ----------


DEFAULT_SEQ_LEN = 8192  # 上下文窗口 = 序列长度
DEFAULT_EOS_TOKEN_ID = 32000  # <|endoftext|>


# ---------- Packer ----------


@dataclass
class Packer:
    """把 token 流打包成 (N, seq_len) uint16 array。

    设计：
    - 增量写入：流式接收 token id，凑满 seq_len 即 flush 到 numpy memmap
    - 不完整尾部丢弃（最后一个 < seq_len 的 buffer 直接丢掉）
    - 文档边界自动加 EOS（除非显式 opt_out）
    - vocab 分布累计（写入 meta.json 用）
    """

    seq_len: int = DEFAULT_SEQ_LEN
    eos_token_id: int = DEFAULT_EOS_TOKEN_ID
    auto_eos: bool = True  # True: 每个 doc 后自动加 EOS；False: 上游负责加

    # 内部统计
    n_tokens_total: int = field(default=0, init=False)
    n_docs: int = field(default=0, init=False)
    vocab_counter: Counter = field(default_factory=Counter, init=False)

    @property
    def n_sequences(self) -> int:
        """已写入的完整序列数。"""
        return self.n_tokens_total // self.seq_len

    def pack_to_memmap(
        self,
        token_iter: Iterable[list[int]],
        output_path: str | Path,
        max_sequences: int = 0,
    ) -> dict:
        """把 token id 流的每个 list 当作一个 doc，打包写入 .bin。

        Args:
            token_iter: 每个元素是一条 doc 的 token id 列表（已 tokenize 完）
            output_path: 输出 .bin 路径（uint16 numpy array, shape (N, seq_len)）
            max_sequences: 最多写入多少行；0 表示不限

        Returns:
            stats dict：{n_tokens, n_docs, n_sequences, output_path}
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        CHUNK_DOCS = 200_000  # 每批累积多少 doc 后 flush
        buffer: list[int] = []
        all_rows: list[np.ndarray] = []  # 每行一个 seq_len 长的 array

        def maybe_flush_buffer():
            nonlocal buffer
            while len(buffer) >= self.seq_len:
                row = np.asarray(buffer[: self.seq_len], dtype=np.uint16)
                all_rows.append(row)
                buffer = buffer[self.seq_len :]

        doc_count = 0
        for doc_tokens in token_iter:
            # 统计 + 加 EOS
            if doc_tokens:
                buffer.extend(doc_tokens)
                self.vocab_counter.update(doc_tokens)
                self.n_tokens_total += len(doc_tokens)
                self.n_docs += 1
            if self.auto_eos:
                buffer.append(self.eos_token_id)
                self.vocab_counter[self.eos_token_id] += 1
                self.n_tokens_total += 1
            doc_count += 1

            maybe_flush_buffer()

            # 检查 max_sequences 上限
            if max_sequences and len(all_rows) >= max_sequences:
                break

            # 周期性打印进度
            if doc_count % CHUNK_DOCS == 0:
                print(
                    f"[pack] {doc_count:,} docs → {len(all_rows):,} sequences "
                    f"({self.n_tokens_total:,} tokens)"
                )

        # 最后可能还有 < seq_len 的 buffer —— 丢弃（plan 规定）
        if buffer:
            print(
                f"[pack] 丢弃尾部 {len(buffer)} tokens（不足一个 seq_len={self.seq_len}）"
            )

        # 写入 .npy（即使空也要返回 stats，不抛异常）
        if all_rows:
            arr = np.stack(all_rows, axis=0)
            np.save(output_path, arr)
            output_exists = True
        else:
            arr = np.zeros((0, self.seq_len), dtype=np.uint16)
            output_exists = False

        stats = {
            "n_tokens": int(self.n_tokens_total),
            "n_docs": int(self.n_docs),
            "n_sequences": int(arr.shape[0]),
            "seq_len": int(self.seq_len),
            "output_path": str(output_path),
            "output_shape": list(arr.shape),
            "output_dtype": str(arr.dtype),
            "output_exists": output_exists,
        }
        print(
            f"[pack] 完成：{stats['n_sequences']:,} 序列 × {self.seq_len} tokens "
            f"= {stats['n_tokens']:,} tokens；输出 {output_path}"
        )
        return stats


# ---------- meta.json ----------


def write_meta(
    output_dir: str | Path,
    vocab_counter: Counter,
    n_tokens: int,
    n_docs: int,
    n_sequences: int,
    seq_len: int,
    source_name: str = "",
    extra: dict | None = None,
    top_k: int = 100,
) -> None:
    """写 meta.json：token 总数、序列数、vocab top-k 分布等。

    Args:
        output_dir: meta.json 输出目录
        vocab_counter: Packer 累计的 vocab 计数
        n_tokens / n_docs / n_sequences / seq_len: 统计
        source_name: 数据源名（"fineweb_edu" / "chinese_fineweb_edu" 等）
        extra: 附加字段（如 source 路径、配额等）
        top_k: vocab top-k 多少写入
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "source": source_name,
        "n_tokens": n_tokens,
        "n_docs": n_docs,
        "n_sequences": n_sequences,
        "seq_len": seq_len,
        "vocab_top": vocab_counter.most_common(top_k),
    }
    if extra:
        meta.update(extra)
    meta_path = output_dir / "meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[meta] 写入 {meta_path}")


# ---------- 便利函数 ----------


def pack_tokens_to_file(
    token_iter: Iterable[list[int]],
    output_path: str | Path,
    seq_len: int = DEFAULT_SEQ_LEN,
    eos_token_id: int = DEFAULT_EOS_TOKEN_ID,
    auto_eos: bool = True,
    max_sequences: int = 0,
    write_meta_json: bool = True,
    source_name: str = "",
) -> dict:
    """便利函数：单文件 token 流打包。

    用法：
        stats = pack_tokens_to_file(
            token_iter=tokenize_batch(texts, tokenizer_path),
            output_path="checkpoints/tokenized/english.npy",
            seq_len=8192,
        )
    """
    packer = Packer(seq_len=seq_len, eos_token_id=eos_token_id, auto_eos=auto_eos)
    stats = packer.pack_to_memmap(token_iter, output_path, max_sequences=max_sequences)
    if write_meta_json:
        write_meta(
            output_dir=Path(output_path).parent,
            vocab_counter=packer.vocab_counter,
            n_tokens=packer.n_tokens_total,
            n_docs=packer.n_docs,
            n_sequences=stats["n_sequences"],
            seq_len=seq_len,
            source_name=source_name,
        )
    return stats