"""Day4 端到端集成测试 —— Step 6。

把 dataset → sampler → collate → loss 串起来，模拟 Day9 训练循环的最小数据通路。
不依赖 GPU（CPU 即可），不依赖真实大文件（小 bin 即可验证）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.data.collate import collate_packed_sequences
from src.data.dataset import PackedDataset
from src.data.sampler import IndexedBatchSampler, MultiBinSampler
from src.train.loss import NextTokenLoss
from tools.precompute_sidecars import precompute_doc_lengths, precompute_source_labels


# ---------- 工具：构造 2 个小 bin ----------


@pytest.fixture
def two_bin_setup(tmp_path):
    """构造 fineweb_edu + chinese 两个小 bin + sidecar，返回路径。"""
    # bin0: fineweb (50 行 × 16 tokens)
    bin0 = tmp_path / "fineweb.npy"
    np.save(bin0, np.random.default_rng(0).integers(0, 30000, (50, 16), dtype=np.uint16))
    src0 = precompute_source_labels(bin0, source_id=0)
    doc0 = precompute_doc_lengths(bin0)

    # bin1: chinese (30 行 × 16 tokens)
    bin1 = tmp_path / "chinese.npy"
    np.save(bin1, np.random.default_rng(1).integers(0, 30000, (30, 16), dtype=np.uint16))
    src1 = precompute_source_labels(bin1, source_id=1)
    doc1 = precompute_doc_lengths(bin1)

    return {
        "fineweb": {"bin": Path(bin0), "src": Path(src0), "doc": Path(doc0)},
        "chinese": {"bin": Path(bin1), "src": Path(src1), "doc": Path(doc1)},
    }


# ---------- 单 bin 端到端 ----------


def test_single_bin_end_to_end(two_bin_setup):
    """PackedDataset → IndexedBatchSampler → collate → NextTokenLoss(uniform)"""
    info = two_bin_setup["fineweb"]
    ds = PackedDataset(info["bin"], src_path=info["src"], doc_path=info["doc"])

    sampler = IndexedBatchSampler(ds, batch_size=4, seed=42)
    loss_fn = NextTokenLoss()  # uniform

    n_batches = 0
    losses = []
    for batch_indices in sampler:
        samples = [ds[i] for i in batch_indices]
        batch = collate_packed_sequences(samples)

        input_ids = batch["input_ids"]      # (B, L)
        targets = input_ids[:, 1:]          # (B, L-1) next-token target
        inputs = input_ids[:, :-1]          # (B, L-1)

        # fake logits: just use a Linear from vocab=32001 → hidden=64 → vocab
        # 用一个最小模型，确保 logits 形状正确
        V = 32001
        if not hasattr(test_single_bin_end_to_end, "_model"):
            torch.manual_seed(0)
            emb = nn.Embedding(V, 16)
            head = nn.Linear(16, V)
            test_single_bin_end_to_end._model = nn.Sequential(emb, head)
        model = test_single_bin_end_to_end._model

        logits = model(inputs)  # (B, L-1, V)
        loss = loss_fn(logits, targets, doc_lengths=batch.get("doc_length"))
        losses.append(loss.item())
        n_batches += 1

    assert n_batches > 0
    assert all(0 < l < 100 for l in losses), f"loss out of range: {losses}"


# ---------- 多 bin 端到端 ----------


def test_multi_bin_end_to_end(two_bin_setup):
    """MultiBinSampler(80/20) → 各自 dataset → collate → NextTokenLoss(uniform)。"""
    paths = [
        two_bin_setup["fineweb"]["bin"],
        two_bin_setup["chinese"]["bin"],
    ]
    sampler = MultiBinSampler(paths, ratios=[0.8, 0.2], batch_size=4, seed=42)

    # 每 bin 一份 dataset
    ds_list = [
        PackedDataset(
            paths[0],
            src_path=two_bin_setup["fineweb"]["src"],
            doc_path=two_bin_setup["fineweb"]["doc"],
        ),
        PackedDataset(
            paths[1],
            src_path=two_bin_setup["chinese"]["src"],
            doc_path=two_bin_setup["chinese"]["doc"],
        ),
    ]

    n_batches = 0
    for batch in sampler:  # batch = list of (bin_id, row_idx)
        # 按 bin 分组（实际同 bin 一 batch，但保险起见分组）
        by_bin = {0: [], 1: []}
        for bin_id, row_idx in batch:
            by_bin[bin_id].append(row_idx)

        for bin_id, row_indices in by_bin.items():
            if not row_indices:
                continue
            ds = ds_list[bin_id]
            samples = [ds[i] for i in row_indices]
            batch_dict = collate_packed_sequences(samples)

            assert batch_dict["input_ids"].shape[0] == len(row_indices)
            assert batch_dict["source_id"].tolist() == [bin_id] * len(row_indices)
        n_batches += 1

    assert n_batches > 0


# ---------- 多 bin + source_weighted loss ----------


def test_multi_bin_with_source_weighted(two_bin_setup):
    """多 bin + source 反比加权 loss：能跑通且 source_id 一致。"""
    paths = [
        two_bin_setup["fineweb"]["bin"],
        two_bin_setup["chinese"]["bin"],
    ]
    sampler = MultiBinSampler(paths, ratios=[0.8, 0.2], batch_size=4, seed=42, cycle_size=10)
    ds_list = [
        PackedDataset(
            paths[0],
            src_path=two_bin_setup["fineweb"]["src"],
            doc_path=two_bin_setup["fineweb"]["doc"],
        ),
        PackedDataset(
            paths[1],
            src_path=two_bin_setup["chinese"]["src"],
            doc_path=two_bin_setup["chinese"]["doc"],
        ),
    ]
    loss_fn = NextTokenLoss(source_ratios={0: 0.8, 1: 0.2})

    losses = []
    for batch in sampler:
        by_bin = {0: [], 1: []}
        for bin_id, row_idx in batch:
            by_bin[bin_id].append(row_idx)

        for bin_id, row_indices in by_bin.items():
            if not row_indices:
                continue
            ds = ds_list[bin_id]
            batch_dict = collate_packed_sequences([ds[i] for i in row_indices])

            B, L = batch_dict["input_ids"].shape
            V = 32001
            torch.manual_seed(0)
            logits = torch.randn(B, L, V)
            targets = batch_dict["input_ids"]
            loss = loss_fn(
                logits[:, :-1],
                targets[:, 1:],
                source_ids=batch_dict["source_id"],
            )
            losses.append(loss.item())

    assert len(losses) > 0
    assert all(l > 0 for l in losses)


# ---------- 多 bin + doc_length_weighted loss ----------


def test_multi_bin_with_doc_weighted(two_bin_setup):
    """多 bin + doc_length 加权 loss：能跑通且 doc_length 一致。"""
    paths = [
        two_bin_setup["fineweb"]["bin"],
        two_bin_setup["chinese"]["bin"],
    ]
    sampler = MultiBinSampler(paths, ratios=[0.5, 0.5], batch_size=4, seed=42, cycle_size=10)
    ds_list = [
        PackedDataset(
            paths[0],
            src_path=two_bin_setup["fineweb"]["src"],
            doc_path=two_bin_setup["fineweb"]["doc"],
        ),
        PackedDataset(
            paths[1],
            src_path=two_bin_setup["chinese"]["src"],
            doc_path=two_bin_setup["chinese"]["doc"],
        ),
    ]
    loss_fn = NextTokenLoss(weight_by_doc_length=True)

    losses = []
    for batch in sampler:
        by_bin = {0: [], 1: []}
        for bin_id, row_idx in batch:
            by_bin[bin_id].append(row_idx)

        for bin_id, row_indices in by_bin.items():
            if not row_indices:
                continue
            ds = ds_list[bin_id]
            batch_dict = collate_packed_sequences([ds[i] for i in row_indices])

            B, L = batch_dict["input_ids"].shape
            V = 32001
            torch.manual_seed(0)
            logits = torch.randn(B, L, V)
            targets = batch_dict["input_ids"]
            # doc_length 也要 shift: 取 target[:, 1:] 对应的 doc_length[:, 1:]
            doc = batch_dict["doc_length"]
            loss = loss_fn(
                logits[:, :-1],
                targets[:, 1:],
                doc_lengths=doc[:, 1:],
            )
            losses.append(loss.item())

    assert len(losses) > 0
    assert all(l > 0 for l in losses)


# ---------- 同 bin 一 batch 不变量 ----------


def test_multi_bin_same_bin_per_batch(two_bin_setup):
    """MultiBinSampler 保证同 batch 内来自同一 bin（设计不变量）。"""
    paths = [
        two_bin_setup["fineweb"]["bin"],
        two_bin_setup["chinese"]["bin"],
    ]
    sampler = MultiBinSampler(paths, ratios=[0.7, 0.3], batch_size=4, seed=42, cycle_size=10)

    for batch in sampler:
        bin_ids = {bin_id for bin_id, _ in batch}
        assert len(bin_ids) == 1, f"batch {batch} spans multiple bins: {bin_ids}"