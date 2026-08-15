"""MinHash LSH 文档级去重 —— Day3 Step 2。

算法（标准 MinHash LSH）：
1. 把文档切成 5-gram character shingles
2. 对每文档算 128 个 MinHash 签名值（不同 salt 的 SHA-1 取前 4 字节）
3. LSH banding：20 bands × 7 rows；阈值 ≈ (1/20)^(1/7) ≈ 0.71
4. 候选对：任意一个 band-hash 碰撞则视为候选重复
5. 候选确认：精确 Jaccard ≥ threshold → 视为重复，丢弃

设计取舍：
- 自实现 MinHash（不依赖 datasketch 等库；匹配项目"无第三方封装"原则）
- 用 SHA-1 做 hash 函数（标准库即可，无新依赖）
- 签名存为 uint32 numpy array（紧凑，CPU/GPU 友好）
- 中英文统一用 char-level 5-gram（避免中文分词不一致）

内存预算（生产）：
- 48B tokens English ≈ 96M docs (avg 500 tokens)
- 签名：96M × 128 × 4 bytes = 48 GB
- LSH band index：96M × 20 × 8 bytes = 15 GB
- 总计 ~63 GB（远超 Colab 临时盘，必须在 Drive 上分片处理）
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np


# ---------- 默认参数 ----------


DEFAULT_NUM_PERM = 128            # MinHash 排列数（128 是 FineWeb / Dolma 标准）
DEFAULT_NGRAM = 5                  # character n-gram 大小
DEFAULT_THRESHOLD = 0.7            # Jaccard 相似度阈值（精确确认时用）
DEFAULT_BANDS = 16                 # LSH bands
DEFAULT_ROWS = 8                   # LSH rows（16 × 8 = 128 = num_perm）

# 注：plan 中提过 20 × 7 配置（threshold ≈ 0.71），但 140 perm 非标准；
# 改用 16 × 8 后 P(candidate) = 0.5 落在 s ≈ 0.83（更严格，去重质量更好）。
# 实际阈值由精确 Jaccard 二次确认，不只看 LSH 候选概率。


# ---------- 5-gram shingling ----------


def text_to_shingles(text: str, ngram: int = DEFAULT_NGRAM) -> set[str]:
    """把文本切成字符级 n-gram shingles（去重后 set）。

    设计要点：
    - 字符级而非词级：中英文统一，避免中文分词不一致
    - 用 text 直接切片，Python str 是 Unicode 码点序列；中英文混排都正确
    - 返回 set 而非 list：MinHash 只需要"是否存在"，重复 shingle 不影响结果
    """
    if len(text) < ngram:
        # 短文本当作单个 shingle（虽然永远不会过 length filter）
        return {text}
    return {text[i : i + ngram] for i in range(len(text) - ngram + 1)}


# ---------- MinHash 签名 ----------


@dataclass
class MinHasher:
    """MinHash 签名计算器。

    用 num_perm 个不同 salt 的 SHA-1 哈希，取前 4 字节作为 uint32 哈希值。
    每个 shingle 算出 num_perm 个哈希，取 min 即得 MinHash 签名。
    """

    num_perm: int = DEFAULT_NUM_PERM

    def _hash_shingle(self, shingle: str, perm_idx: int) -> int:
        """对 shingle 在 perm_idx 排列下的哈希值（uint32）。"""
        # 8 字节 salt 前缀 + UTF-8 编码的 shingle
        h = hashlib.sha1(f"perm{perm_idx:04d}|".encode("utf-8") + shingle.encode("utf-8"))
        return struct.unpack("<I", h.digest()[:4])[0]

    def signature(self, shingles: Iterable[str]) -> np.ndarray:
        """计算 MinHash 签名（uint32 array，shape=(num_perm,)）。

        对每个排列 i：signature[i] = min(hash_shingle(s, i) for s in shingles)
        """
        sig = np.full(self.num_perm, np.iinfo(np.uint32).max, dtype=np.uint32)
        shingle_list = list(shingles)
        if not shingle_list:
            return sig
        for perm_idx in range(self.num_perm):
            best = np.iinfo(np.uint32).max
            for sh in shingle_list:
                h = self._hash_shingle(sh, perm_idx)
                if h < best:
                    best = h
            sig[perm_idx] = best
        return sig


def estimate_jaccard(sig1: np.ndarray, sig2: np.ndarray) -> float:
    """从两个 MinHash 签名估算 Jaccard 相似度（相等的位数 / 总数）。"""
    if sig1.shape != sig2.shape:
        raise ValueError(f"signature shape mismatch: {sig1.shape} vs {sig2.shape}")
    return float(np.mean(sig1 == sig2))


def exact_jaccard(set1: set[str], set2: set[str]) -> float:
    """精确 Jaccard 相似度（用于验证 MinHash 估算）。"""
    if not set1 and not set2:
        return 1.0
    if not set1 or not set2:
        return 0.0
    inter = len(set1 & set2)
    union = len(set1 | set2)
    return inter / union


# ---------- MinHash LSH 索引 ----------


@dataclass
class MinHashLSH:
    """MinHash LSH 索引（用于候选检索）。

    把 num_perm 个签名值切成 bands 行；对每 band 求该 band 行哈希值的 band-hash。
    band-hash 相同的两个文档互为候选。
    """

    threshold: float = DEFAULT_THRESHOLD
    num_perm: int = DEFAULT_NUM_PERM
    bands: int = DEFAULT_BANDS
    rows: int = DEFAULT_ROWS

    def __post_init__(self) -> None:
        if self.bands * self.rows != self.num_perm:
            raise ValueError(
                f"bands × rows = {self.bands} × {self.rows} = {self.bands * self.rows} "
                f"!= num_perm {self.num_perm}"
            )

    def band_hashes(self, signature: np.ndarray) -> list[int]:
        """计算每 band 的 band-hash（Python int 列表）。"""
        hashes = []
        for b in range(self.bands):
            start = b * self.rows
            end = start + self.rows
            band_sig = signature[start:end]
            # 把 band 内 rows 个 uint32 打包成 bytes 再 hash
            band_bytes = band_sig.tobytes()
            h = hashlib.md5(band_bytes).digest()
            hashes.append(struct.unpack("<q", h[:8])[0])  # signed int64
        return hashes


# ---------- 流式 Deduper ----------


@dataclass
class Deduper:
    """流式去重器（stateful）。

    用法：
        deduper = Deduper(threshold=0.7)
        for doc_text in corpus:
            if deduper.is_unique(doc_text):
                yield doc_text
            # else: 跳过（视为重复）

    内部状态：
    - 已见 doc 的 MinHash 签名（紧凑存）
    - LSH band 索引（band_hash → doc_id 列表）

    内存：每个 doc ~ (num_perm × 4 + bands × 8) bytes
        默认 128 perm + 20 bands → 672 bytes/doc
        1M docs → 672 MB；10M docs → 6.7 GB（生产需分片）
    """

    threshold: float = DEFAULT_THRESHOLD
    num_perm: int = DEFAULT_NUM_PERM
    ngram: int = DEFAULT_NGRAM
    bands: int = DEFAULT_BANDS
    rows: int = DEFAULT_ROWS

    hasher: MinHasher = field(init=False)
    lsh: MinHashLSH = field(init=False)

    # 已见 doc 的签名 + 集合（num_perm × uint32，set 用于精确 Jaccard 确认）
    _seen_sigs: list[np.ndarray] = field(default_factory=list, init=False)
    _seen_shingles: list[set[str]] = field(default_factory=list, init=False)
    _band_index: dict[int, list[int]] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.hasher = MinHasher(num_perm=self.num_perm)
        self.lsh = MinHashLSH(
            threshold=self.threshold,
            num_perm=self.num_perm,
            bands=self.bands,
            rows=self.rows,
        )

    @property
    def n_seen(self) -> int:
        return len(self._seen_sigs)

    def _candidate_doc_ids(self, band_hashes_list: list[int]) -> set[int]:
        """返回所有 band 碰撞的 doc_id 集合。"""
        candidates: set[int] = set()
        for bh in band_hashes_list:
            if bh in self._band_index:
                candidates.update(self._band_index[bh])
        return candidates

    def _is_duplicate_of(
        self,
        shingles: set[str],
        signature: np.ndarray,
        candidates: Iterable[int],
    ) -> bool:
        """在候选中确认是否有重复（精确 Jaccard ≥ threshold）。"""
        for doc_id in candidates:
            # 先用 MinHash 估算做快筛（避免昂贵的 set Jaccard）
            estimated = estimate_jaccard(signature, self._seen_sigs[doc_id])
            if estimated < self.threshold * 0.8:  # 留 20% 余量
                continue
            # 精确确认
            exact = exact_jaccard(shingles, self._seen_shingles[doc_id])
            if exact >= self.threshold:
                return True
        return False

    def is_unique(self, text: str) -> bool:
        """判断 text 是否唯一（True = 未见过；False = 重复）。

        副作用：唯一时把 text 加入内部索引。
        """
        shingles = text_to_shingles(text, ngram=self.ngram)
        signature = self.hasher.signature(shingles)
        band_hashes_list = self.lsh.band_hashes(signature)
        candidates = self._candidate_doc_ids(band_hashes_list)

        if self._is_duplicate_of(shingles, signature, candidates):
            return False

        # 唯一：加入索引
        doc_id = len(self._seen_sigs)
        self._seen_sigs.append(signature)
        self._seen_shingles.append(shingles)
        for bh in band_hashes_list:
            self._band_index.setdefault(bh, []).append(doc_id)
        return True


def dedup_stream(texts: Iterable[str], threshold: float = DEFAULT_THRESHOLD) -> Iterable[str]:
    """便利函数：流式过滤，返回唯一文档。

    用法：
        unique = dedup_stream(text_iter, threshold=0.7)
        for text in unique:
            process(text)
    """
    deduper = Deduper(threshold=threshold)
    for text in texts:
        if deduper.is_unique(text):
            yield text