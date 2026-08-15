"""批量 tokenize —— Day3 Step 3。

调用 Day2 BPETokenizer.encode() 做并行 tokenize：
- multiprocessing.Pool + initializer：worker 启动时一次性加载 tokenizer，规避每条 pickle
- 流式接口：避免一次性累积所有 token id 到内存（生产 60B tokens 不能放内存）
- chunksize 调优：每 worker 一次处理多条文本，减少 IPC 开销

设计取舍：
- multiprocessing 而非 threading：BPETokenizer.encode 大量 hashlib 调用虽释放 GIL，
  但仍有 Python-level loop（_bpe 循环、word_freqs 等），多进程能拿真并行
- Pool 而非 Process：自动 worker 复用，API 简单
- initializer 而非 globals：避免 Windows spawn 模式下 pickle 整个模块
"""

from __future__ import annotations

import multiprocessing as mp
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional

from ..tokenizer import BPETokenizer


# ---------- Worker 全局状态（init_worker 设置）----------


_WORKER_TOKENIZER: Optional[BPETokenizer] = None


def _init_worker(tokenizer_path: str) -> None:
    """Pool worker 初始化：一次性加载 BPETokenizer。

    每个 worker 进程启动时调用一次；之后该 worker 内所有 tokenize_one 共享此 tokenizer。
    """
    global _WORKER_TOKENIZER
    tok = BPETokenizer()
    tok.load(tokenizer_path)
    _WORKER_TOKENIZER = tok


def _tokenize_one(text: str) -> list[int]:
    """Worker 端单条 tokenize（依赖 _init_worker 设置的全局 tokenizer）。"""
    if _WORKER_TOKENIZER is None:
        raise RuntimeError("worker 未初始化 tokenizer（_init_worker 未调用）")
    return _WORKER_TOKENIZER.encode(text)


# ---------- 批量并行 API ----------


def tokenize_batch(
    texts: Iterable[str],
    tokenizer_path: str | Path,
    num_workers: int = 4,
    chunksize: int = 64,
) -> Iterator[list[int]]:
    """并行 tokenize 文本流，逐条 yield token id 列表。

    Args:
        texts: 文本 iterable（可以是 generator，节省内存）
        tokenizer_path: tokenizer.json 路径（Day2 save() 产出）
        num_workers: worker 进程数；默认 4（Colab T4 8 CPU 留一半给 data loader）
        chunksize: 每个 worker 一次处理的文本数；越大 IPC 开销越小，但内存占用越大

    Yields:
        每条文本对应的 token id 列表（输入顺序与输出一致）
    """
    if num_workers < 1:
        raise ValueError("num_workers 必须 >= 1")
    if num_workers == 1:
        # 单进程路径：避免 Pool 开销，直接串行
        tok = BPETokenizer()
        tok.load(tokenizer_path)
        for text in texts:
            yield tok.encode(text)
        return

    # 多进程：Pool + initializer
    pool = mp.Pool(
        processes=num_workers,
        initializer=_init_worker,
        initargs=(str(tokenizer_path),),
    )
    try:
        # imap 保证输入顺序；chunksize 控制 IPC 粒度
        for ids in pool.imap(_tokenize_one, texts, chunksize=chunksize):
            yield ids
    finally:
        pool.close()
        pool.join()


# ---------- 工具函数 ----------


def count_tokens_batch(
    texts: Iterable[str],
    tokenizer_path: str | Path,
    num_workers: int = 4,
    chunksize: int = 64,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Iterator[tuple[int, int]]:
    """批量 tokenize + 累计 token 数；每条返回 (text_idx, token_count)。

    Args:
        progress_callback: 可选回调，每处理 N 条调用一次 callback(text_idx, cumulative_tokens)
            用于实时打印进度（无外部 tqdm 依赖）
    """
    cumulative = 0
    for idx, ids in enumerate(
        tokenize_batch(texts, tokenizer_path, num_workers=num_workers, chunksize=chunksize)
    ):
        n = len(ids)
        cumulative += n
        yield idx, n
        if progress_callback is not None and (idx + 1) % 1000 == 0:
            progress_callback(idx + 1, cumulative)


def sum_token_counts(
    texts: Iterable[str],
    tokenizer_path: str | Path,
    num_workers: int = 4,
    chunksize: int = 64,
) -> int:
    """便利：只返回总 token 数（不产出 id 列表，更省内存）。

    适用场景：抽样统计 token 数 / 估算配额达标。
    """
    total = 0
    for ids in tokenize_batch(texts, tokenizer_path, num_workers, chunksize):
        total += len(ids)
    return total