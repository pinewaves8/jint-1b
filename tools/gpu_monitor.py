"""GPU 显存监控工具。

用法 A —— 上下文管理器：
    from tools.gpu_monitor import GPUMonitor
    with GPUMonitor(label="pretrain_step"):
        do_work()
    # 退出时自动打印耗时 + 显存峰值

用法 B —— 即时快照：
    from tools.gpu_monitor import snapshot
    snapshot()

用法 C —— 模型逐层显存：
    from tools.gpu_monitor import model_memory_breakdown
    model_memory_breakdown(model)
"""

import time
from contextlib import contextmanager

import torch


def snapshot(prefix: str = "[GPU]") -> None:
    """打印当前 GPU 显存快照（不重置峰值）。"""
    if not torch.cuda.is_available():
        print(f"{prefix} CUDA 不可用")
        return
    alloc = torch.cuda.memory_allocated() / 1024**3
    reserved = torch.cuda.memory_reserved() / 1024**3
    peak = torch.cuda.max_memory_allocated() / 1024**3
    print(
        f"{prefix} 已分配 {alloc:.2f}G | 已预留 {reserved:.2f}G | 峰值 {peak:.2f}G"
    )


@contextmanager
def GPUMonitor(label: str = ""):
    """上下文管理器：进入时重置峰值，退出时打印摘要。

    Args:
        label: 用于标记这段监控覆盖哪个阶段（pretrain_step / eval_pass 等）。
    """
    suffix = f" [{label}]" if label else ""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.time()
    try:
        yield
    finally:
        elapsed = time.time() - t0
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            alloc = torch.cuda.memory_allocated() / 1024**3
            peak = torch.cuda.max_memory_allocated() / 1024**3
            print(
                f"[GPU]{suffix} 用时 {elapsed:.2f}s | "
                f"当前 {alloc:.2f}G | 峰值 {peak:.2f}G"
            )
        else:
            print(f"[GPU]{suffix} 用时 {elapsed:.2f}s | CUDA 不可用")


def model_memory_breakdown(model: torch.nn.Module) -> None:
    """打印模型各参数张量的显存占用。

    注：仅打印参数本身的字节数，不包含激活 / 优化器状态 —— 这些会在 Day10 消融里
    与 GPUMonitor 配合统计。
    """
    if not torch.cuda.is_available():
        print("[GPU] CUDA 不可用，跳过 model_memory_breakdown")
        return
    model.cuda()
    total_bytes = 0
    total_params = 0
    print(f"{'Parameter':<60} {'Count':>14} {'GB':>8}")
    print("-" * 84)
    for name, p in model.named_parameters():
        n = p.numel()
        gb = n * p.element_size() / 1024**3
        total_bytes += gb
        total_params += n
        print(f"{name:<60} {n:>14,} {gb:>8.4f}")
    print("-" * 84)
    print(f"{'TOTAL':<60} {total_params:>14,} {total_bytes:>8.4f}")


def reset_peak() -> None:
    """重置峰值统计（用于训练 step 间清零）。"""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    print("GPU 显存监控 —— 当前状态")
    snapshot()
