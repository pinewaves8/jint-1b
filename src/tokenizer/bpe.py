"""Byte-level BPE Tokenizer（SentencePiece 风格，与 Llama 2 / Kimi K2 同路线）。

用法：
    from src.tokenizer import BPETokenizer

    tok = BPETokenizer()
    tok.train(corpus_path="data/fineweb_edu_1gb.txt", vocab_size=32000)
    tok.save("checkpoints/tokenizer/tokenizer.json")

    # 之后可重新加载
    tok2 = BPETokenizer()
    tok2.load("checkpoints/tokenizer/tokenizer.json")

    ids = tok.encode("SELECT * FROM users;")
    text = tok.decode(ids)
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Optional

from .pretokenize import (
    _BYTE_TO_UNICODE,
    decode_unicode_to_bytes,
    pretokenize,
)
from .special_tokens import SPECIAL_TOKENS


class BPETokenizer:
    """Byte-level BPE tokenizer（与 Llama 2 / Kimi K2 算法一致）。"""

    def __init__(self) -> None:
        self.encoder: dict[str, int] = {}        # token 字面 → id
        self.decoder: dict[int, str] = {}        # id → token 字面
        self.bpe_ranks: dict[tuple[str, str], int] = {}  # (pair) → merge rank
        self.cache: dict[str, list[str]] = {}    # word → token list（编码缓存）
        self.special_tokens: list[str] = []
        self.special_to_id: dict[str, int] = {}
        self.id_to_special: dict[int, str] = {}

    # ---------- 训练 ----------

    def train(
        self,
        corpus_path: str,
        vocab_size: int = 32000,
        verbose: bool = True,
    ) -> None:
        """从文本语料训练 BPE。

        Args:
            corpus_path: 文本文件路径（UTF-8）
            vocab_size: BPE 主词表目标大小（不含特殊 token；最终 vocab = vocab_size + len(SPECIAL_TOKENS)）
            verbose: 是否打印训练进度
        """
        if vocab_size < 256:
            raise ValueError("vocab_size must be >= 256 (one token per byte)")

        # Step 1: 读语料，预分词，统计 word 频次
        with open(corpus_path, "r", encoding="utf-8") as f:
            text = f.read()

        if verbose:
            print(f"[BPE] 读入语料 {len(text):,} chars")

        word_freqs = Counter(pretokenize(text))

        if verbose:
            print(f"[BPE] {len(word_freqs):,} unique words")

        # Step 2: 初始化 vocab：每个 byte 一个 token（用 byte-to-unicode 映射）
        # 注意：不能用 [chr(n) for n in range(256)]，因为 pretokenize 把 byte 0x20 (空格) 映射成 'Ġ' (U+0120)。
        # vocab 必须与 pretokenize 的输出字符空间一致，否则训练/编码会出现 KeyError。
        base_vocab = [_BYTE_TO_UNICODE[n] for n in range(256)]
        vocab: list[str] = base_vocab[:]

        # Step 3: 迭代 merge
        num_merges = vocab_size - 256
        for i in range(num_merges):
            # 统计所有 word 中的 pair 频次
            pair_freqs: Counter = Counter()
            for word, freq in word_freqs.items():
                if len(word) < 2:
                    continue
                for j in range(len(word) - 1):
                    pair_freqs[(word[j], word[j + 1])] += freq

            if not pair_freqs:
                if verbose:
                    print(f"[BPE] no more pairs at merge {i}, stop early")
                break

            best_pair = max(pair_freqs, key=pair_freqs.get)
            new_token = best_pair[0] + best_pair[1]

            # 把 word_freqs 中所有 best_pair 合并
            new_word_freqs: dict[tuple[str, ...], int] = {}
            for word, freq in word_freqs.items():
                new_word = self._merge_pair_in_word(word, best_pair, new_token)
                new_word_freqs[new_word] = freq
            word_freqs = new_word_freqs

            vocab.append(new_token)
            self.bpe_ranks[best_pair] = i

            if verbose and (i + 1) % 500 == 0:
                print(
                    f"[BPE] merge {i+1}/{num_merges}: {best_pair} -> "
                    f"freq={pair_freqs[best_pair]:,}"
                )

        # Step 4: 构建 encoder/decoder
        self.encoder = {tok: idx for idx, tok in enumerate(vocab)}
        self.decoder = {idx: tok for tok, idx in self.encoder.items()}
        self.cache = {}

        if verbose:
            print(f"[BPE] 训练完成，bpe_vocab={len(self.encoder):,}")

        # Step 5: 注册特殊 token
        self._register_special_tokens(SPECIAL_TOKENS)

        if verbose:
            print(f"[BPE] 注册 {len(SPECIAL_TOKENS)} 个特殊 token，总 vocab={self.vocab_size:,}")

    @staticmethod
    def _merge_pair_in_word(
        word: tuple[str, ...],
        pair: tuple[str, str],
        new_token: str,
    ) -> tuple[str, ...]:
        """把 word 中所有 pair 替换为 new_token，返回新 word。"""
        new_word: list[str] = []
        i = 0
        while i < len(word):
            if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
                new_word.append(new_token)
                i += 2
            else:
                new_word.append(word[i])
                i += 1
        return tuple(new_word)

    # ---------- 编码 ----------

    def _bpe(self, word: tuple[str, ...]) -> list[str]:
        """对单个 word 应用 BPE merge，返回 token 列表。"""
        word_key = " ".join(word)
        if word_key in self.cache:
            return self.cache[word_key]

        if len(word) < 2:
            tokens = list(word)
        else:
            symbols = list(word)
            while len(symbols) >= 2:
                pairs = [(symbols[i], symbols[i + 1]) for i in range(len(symbols) - 1)]
                best_pair = min(
                    pairs,
                    key=lambda p: self.bpe_ranks.get(p, float("inf")),
                )
                if best_pair not in self.bpe_ranks:
                    break
                symbols = self._merge_pair_in_word(
                    tuple(symbols), best_pair, best_pair[0] + best_pair[1]
                )
                symbols = list(symbols)
            tokens = symbols

        self.cache[word_key] = tokens
        return tokens

    def encode(self, text: str) -> list[int]:
        """把文本编码为 token id 列表。"""
        if not text:
            return []

        # 把 text 按特殊 token 切分（特殊 token 优先匹配，不被 BPE 拆分）
        if self.special_tokens:
            from .special_tokens import PAT as SPECIAL_PAT

            parts: list[tuple[str, str]] = []
            last_end = 0
            for m in SPECIAL_PAT.finditer(text):
                if m.start() > last_end:
                    parts.append(("text", text[last_end:m.start()]))
                parts.append(("special", m.group()))
                last_end = m.end()
            if last_end < len(text):
                parts.append(("text", text[last_end:]))
        else:
            parts = [("text", text)]

        ids: list[int] = []
        for kind, content in parts:
            if kind == "special":
                if content not in self.special_to_id:
                    raise ValueError(f"unknown special token: {content!r}")
                ids.append(self.special_to_id[content])
            else:
                for word in pretokenize(content):
                    for token in self._bpe(word):
                        if token not in self.encoder:
                            raise ValueError(
                                f"token {token!r} not in vocab (training may be incomplete)"
                            )
                        ids.append(self.encoder[token])

        return ids

    # ---------- 解码 ----------

    def decode(self, ids: list[int]) -> str:
        """把 token id 列表解码为文本。"""
        if not ids:
            return ""

        tokens: list[str] = []
        for i in ids:
            if i in self.decoder:
                tokens.append(self.decoder[i])
            elif i in self.id_to_special:
                tokens.append(self.id_to_special[i])
            else:
                raise ValueError(f"unknown token id: {i}")

        text = "".join(tokens)
        try:
            return decode_unicode_to_bytes(text).decode("utf-8", errors="replace")
        except Exception:
            return ""

    # ---------- 特殊 token ----------

    def _register_special_tokens(self, tokens: list[str]) -> None:
        """把特殊 token 追加到 vocab 末尾，分配连续 ID。"""
        next_id = len(self.encoder)
        for tok in tokens:
            if tok in self.encoder:
                # 已存在（不太可能，但防御一下）
                tid = self.encoder[tok]
            else:
                self.encoder[tok] = next_id
                self.decoder[next_id] = tok
                tid = next_id
                next_id += 1
            self.special_to_id[tok] = tid
            self.id_to_special[tid] = tok
            if tok not in self.special_tokens:
                self.special_tokens.append(tok)

    # ---------- 持久化 ----------

    def save(self, path: str | Path) -> None:
        """保存 tokenizer 到 JSON 文件。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "encoder": self.encoder,
            # tuple key 不能 JSON 序列化，转成 list of [str, str, int]
            "bpe_ranks": [
                [pair[0], pair[1], rank] for pair, rank in self.bpe_ranks.items()
            ],
            "special_tokens": list(self.special_tokens),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, path: str | Path) -> None:
        """从 JSON 文件加载 tokenizer。"""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.encoder = data["encoder"]
        self.decoder = {v: k for k, v in self.encoder.items()}
        self.bpe_ranks = {}
        for item in data["bpe_ranks"]:
            self.bpe_ranks[(item[0], item[1])] = item[2]
        self.cache = {}
        self.special_tokens = []
        self.special_to_id = {}
        self.id_to_special = {}
        self._register_special_tokens(data.get("special_tokens", []))

    # ---------- 属性 ----------

    @property
    def vocab_size(self) -> int:
        return len(self.encoder)
