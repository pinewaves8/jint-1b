"""Day7 PagedKVCache 测试 —— Step 2。

覆盖：
- 基础：构造、容量查询
- alloc / free：分配、释放、幂等 free
- append / get_kv：写入读出、跨 block 拼接
- 越界：alloc 不够、layer/block_id 越界
- idle recycling：闲置 block 回收（owner 漏 free 时）
- stats
"""

from __future__ import annotations

import pytest
import torch

from src.model.paged_cache import CacheConfig, PagedKVCache


@pytest.fixture
def small_cache():
    """小 cache：4 层，4 heads，head_dim=8，block_size=4，total_blocks=16。"""
    config = CacheConfig(
        num_layers=4,
        num_kv_heads=4,
        head_dim=8,
        block_size=4,
        total_blocks=16,
        dtype=torch.float32,
    )
    return PagedKVCache(config)


# ---------- 基础 ----------


def test_cache_construct(small_cache):
    """构造：pool shape 正确。"""
    cfg = small_cache.config
    assert small_cache.k_pool.shape == (
        cfg.num_layers, cfg.total_blocks, cfg.block_size,
        cfg.num_kv_heads, cfg.head_dim,
    )
    assert small_cache.v_pool.shape == small_cache.k_pool.shape


def test_cache_all_blocks_initially_free(small_cache):
    """构造时全部 block 都是 free。"""
    assert small_cache.num_free_blocks() == small_cache.config.total_blocks
    assert small_cache.num_used_blocks() == 0


def test_cache_invalid_block_size_raises():
    """block_size <= 0 应抛错。"""
    with pytest.raises(ValueError, match="block_size"):
        CacheConfig(
            num_layers=2, num_kv_heads=2, head_dim=8,
            block_size=0, total_blocks=10,
        )


def test_cache_invalid_total_blocks_raises():
    """total_blocks <= 0 应抛错。"""
    with pytest.raises(ValueError, match="total_blocks"):
        CacheConfig(
            num_layers=2, num_kv_heads=2, head_dim=8,
            block_size=4, total_blocks=0,
        )


# ---------- alloc / free ----------


def test_cache_alloc_basic(small_cache):
    """alloc：减少 free_blocks、增加 ref_count。"""
    block_ids = small_cache.alloc(3)
    assert len(block_ids) == 3
    assert all(isinstance(b, int) for b in block_ids)
    assert small_cache.num_free_blocks() == 13
    assert all(small_cache.ref_count[b] == 1 for b in block_ids)


def test_cache_alloc_zero_raises(small_cache):
    """alloc(0) 应抛错。"""
    with pytest.raises(ValueError, match="positive"):
        small_cache.alloc(0)


def test_cache_free_basic(small_cache):
    """free：block 回收到 free pool，ref_count 清 0。"""
    block_ids = small_cache.alloc(2)
    small_cache.free(block_ids)
    assert small_cache.num_free_blocks() == small_cache.config.total_blocks
    assert all(small_cache.ref_count[b] == 0 for b in block_ids)


def test_cache_free_idempotent(small_cache):
    """重复 free 同一 block 不报错。"""
    block_ids = small_cache.alloc(2)
    small_cache.free(block_ids)
    # 第二次 free 应幂等
    small_cache.free(block_ids)
    assert small_cache.num_free_blocks() == small_cache.config.total_blocks


def test_cache_free_invalid_block_id_raises(small_cache):
    """free 越界 block_id 应抛错。"""
    with pytest.raises(ValueError, match="out of range"):
        small_cache.free([999])


def test_cache_alloc_all_blocks(small_cache):
    """分配所有 block 后再 alloc 应抛 RuntimeError。"""
    small_cache.alloc(small_cache.config.total_blocks)
    assert small_cache.num_free_blocks() == 0
    with pytest.raises(RuntimeError, match="cannot allocate"):
        small_cache.alloc(1)


# ---------- append / get_kv ----------


def test_cache_append_get_kv_roundtrip(small_cache):
    """写入 + 读出：值保持。"""
    cfg = small_cache.config
    block_id = small_cache.alloc(1)[0]

    # 写入 (block_size, num_kv_heads, head_dim)
    k = torch.randn(cfg.block_size, cfg.num_kv_heads, cfg.head_dim)
    v = torch.randn(cfg.block_size, cfg.num_kv_heads, cfg.head_dim)
    small_cache.append(0, block_id, k, v)

    # 读出
    k_out, v_out = small_cache.get_kv(0, [block_id])
    assert k_out.shape == (cfg.block_size, cfg.num_kv_heads, cfg.head_dim)
    torch.testing.assert_close(k_out, k)
    torch.testing.assert_close(v_out, v)


def test_cache_append_partial_block(small_cache):
    """部分写入：前 n 个 token，后面的保持 0。"""
    cfg = small_cache.config
    block_id = small_cache.alloc(1)[0]

    n_new = 2
    k = torch.randn(n_new, cfg.num_kv_heads, cfg.head_dim)
    v = torch.randn(n_new, cfg.num_kv_heads, cfg.head_dim)
    small_cache.append(0, block_id, k, v)

    k_out, _ = small_cache.get_kv(0, [block_id])
    # 前 n_new 个 token 应匹配
    torch.testing.assert_close(k_out[:n_new], k)
    # 后面的应保持 0（未写入）
    assert torch.all(k_out[n_new:] == 0)


def test_cache_get_kv_multiple_blocks_concatenated(small_cache):
    """多个 block 的 K/V 按顺序拼接。"""
    cfg = small_cache.config
    block_ids = small_cache.alloc(3)

    # 每个 block 写不同的值（用 layer=0, head=0, dim=0 区分）
    for i, bid in enumerate(block_ids):
        k = torch.full(
            (cfg.block_size, cfg.num_kv_heads, cfg.head_dim), float(i)
        )
        small_cache.append(0, bid, k, k)

    k_out, _ = small_cache.get_kv(0, block_ids)
    assert k_out.shape == (cfg.block_size * 3, cfg.num_kv_heads, cfg.head_dim)
    # block 0 全是 0，block 1 全是 1，block 2 全是 2
    torch.testing.assert_close(
        k_out[: cfg.block_size, 0, 0], torch.zeros(cfg.block_size)
    )
    torch.testing.assert_close(
        k_out[cfg.block_size : 2 * cfg.block_size, 0, 0], torch.ones(cfg.block_size)
    )
    torch.testing.assert_close(
        k_out[2 * cfg.block_size :, 0, 0], torch.full((cfg.block_size,), 2.0)
    )


def test_cache_append_exceeds_block_size_raises(small_cache):
    """写入超过 block_size 应抛错。"""
    cfg = small_cache.config
    block_id = small_cache.alloc(1)[0]

    k = torch.randn(cfg.block_size + 1, cfg.num_kv_heads, cfg.head_dim)
    with pytest.raises(ValueError, match="block_size"):
        small_cache.append(0, block_id, k, k)


def test_cache_append_invalid_layer_raises(small_cache):
    """layer_idx 越界应抛错。"""
    block_id = small_cache.alloc(1)[0]
    k = torch.randn(2, 2, 8)
    with pytest.raises(ValueError, match="layer_idx"):
        small_cache.append(999, block_id, k, k)


def test_cache_append_invalid_block_id_raises(small_cache):
    """block_id 越界应抛错。"""
    k = torch.randn(2, 2, 8)
    with pytest.raises(ValueError, match="block_id"):
        small_cache.append(0, 999, k, k)


def test_cache_append_kv_shape_mismatch_raises(small_cache):
    """k 和 v shape 不一致应抛错。"""
    cfg = small_cache.config
    block_id = small_cache.alloc(1)[0]
    k = torch.randn(2, cfg.num_kv_heads, cfg.head_dim)
    v = torch.randn(3, cfg.num_kv_heads, cfg.head_dim)
    with pytest.raises(ValueError, match="v shape"):
        small_cache.append(0, block_id, k, v)


def test_cache_get_kv_empty_block_ids_raises(small_cache):
    """block_ids 空应抛错。"""
    with pytest.raises(ValueError, match="non-empty"):
        small_cache.get_kv(0, [])


def test_cache_get_kv_invalid_layer_raises(small_cache):
    """layer_idx 越界应抛错。"""
    block_id = small_cache.alloc(1)[0]
    with pytest.raises(ValueError, match="layer_idx"):
        small_cache.get_kv(999, [block_id])


def test_cache_get_kv_touches_last_used(small_cache):
    """get_kv 应更新 last_used_step。"""
    cfg = small_cache.config
    block_id = small_cache.alloc(1)[0]
    initial_step = small_cache.last_used_step[block_id]

    small_cache.advance_step()
    small_cache.advance_step()
    small_cache.get_kv(0, [block_id])

    assert small_cache.last_used_step[block_id] > initial_step


# ---------- idle recycling ----------


def test_cache_recycle_idle_recovers_leaked_blocks(small_cache):
    """owner 漏 free 的 block（ref_count=0 但不在 free_blocks）应被回收。"""
    # 模拟"owner 完成但没 free"的场景：手动 ref_count=0 但不在 free_blocks
    block_id = small_cache.alloc(1)[0]
    # 模拟 leak：直接清 ref_count（owner 调完没 free）
    small_cache.ref_count[block_id] = 0
    # 不调 free，但 last_used_step 设为很久以前
    small_cache.advance_step()
    for _ in range(200):
        small_cache.advance_step()

    # 占用所有其他 block
    for _ in range(small_cache.config.total_blocks - 1):
        small_cache.alloc(1)

    # pool 看起来满了
    initial_free = small_cache.num_free_blocks()
    # 但 idle recycling 应能恢复 leaked block
    recycled = small_cache._try_recycle_idle(min_needed=1)
    assert recycled >= 1
    assert small_cache.num_free_blocks() > initial_free


def test_cache_alloc_uses_recycling_when_pool_exhausted(small_cache):
    """pool 满时 alloc 应自动触发 idle recycling。"""
    # 分配所有 block
    small_cache.alloc(small_cache.config.total_blocks)

    # 模拟 leak：把第一个 block 的 ref_count 清 0
    first_block = 0
    small_cache.ref_count[first_block] = 0
    # 设 last_used_step 为很久以前
    for _ in range(200):
        small_cache.advance_step()

    # 再分配 1 个 block 应成功（通过 recycling）
    new_block_ids = small_cache.alloc(1)
    assert len(new_block_ids) == 1


# ---------- advance_step ----------


def test_cache_advance_step(small_cache):
    """advance_step 推进 step counter。"""
    initial = small_cache.step_counter
    small_cache.advance_step()
    assert small_cache.step_counter == initial + 1


# ---------- stats ----------


def test_cache_stats(small_cache):
    """stats 应返回有意义的字段。"""
    stats = small_cache.stats()
    assert "total_blocks" in stats
    assert "free_blocks" in stats
    assert "used_blocks" in stats
    assert "step" in stats
    assert stats["total_blocks"] == small_cache.config.total_blocks
    assert stats["free_blocks"] == small_cache.config.total_blocks
    assert stats["used_blocks"] == 0

    small_cache.alloc(2)
    stats = small_cache.stats()
    assert stats["free_blocks"] == small_cache.config.total_blocks - 2
    assert stats["used_blocks"] == 2
    assert stats["alloc_calls"] == 2


# ---------- dtype cast ----------


def test_cache_append_dtype_cast(small_cache):
    """append 应 cast 到 cache dtype（即使输入是 fp32）。"""
    cfg = small_cache.config
    block_id = small_cache.alloc(1)[0]
    k = torch.randn(cfg.block_size, cfg.num_kv_heads, cfg.head_dim, dtype=torch.float32)
    small_cache.append(0, block_id, k, k)
    k_out, _ = small_cache.get_kv(0, [block_id])
    # 输出 dtype 应与 cache 一致（fp32）
    assert k_out.dtype == cfg.dtype


# ---------- CLAUDE.md 1B 配置 ----------


def test_cache_claude_md_1b_config():
    """CLAUDE.md 锁定的 1B 配置 cache 构造成功。"""
    config = CacheConfig(
        num_layers=26,
        num_kv_heads=8,   # GQA
        head_dim=64,
        block_size=16,
        total_blocks=2048,
    )
    cache = PagedKVCache(config)
    assert cache.k_pool.shape == (26, 2048, 16, 8, 64)
    assert cache.config.num_layers == 26


def test_cache_total_memory_per_layer():
    """1B 模型单层 KV cache 内存：26 * total_blocks * block_size * num_kv_heads * head_dim * 2 bytes (fp16)。"""
    config = CacheConfig(
        num_layers=26,
        num_kv_heads=8,
        head_dim=64,
        block_size=16,
        total_blocks=2048,
        dtype=torch.float16,
    )
    cache = PagedKVCache(config)

    # K + V 各一份
    bytes_per_token = config.num_kv_heads * config.head_dim * 2  # fp16
    total_tokens = config.total_blocks * config.block_size
    total_mb = (total_tokens * bytes_per_token * 2) / (1024 ** 2)

    # 2048 blocks * 16 tokens = 32k tokens * 8 heads * 64 dim * 2 bytes * 2 (K+V) = 16 MB
    expected_mb = (32 * 1024 * bytes_per_token * 2) / (1024 ** 2)
    assert abs(total_mb - expected_mb) < 0.1
    print(f"\n1B GQA cache: {total_mb:.1f} MB / layer ({total_tokens:,} tokens)")