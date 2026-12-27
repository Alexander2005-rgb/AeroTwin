"""GPU acceleration, OOM recovery, gradient accumulation, and workload benchmarking."""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


def try_compile_model(
    model: nn.Module,
    device: Optional[torch.device] = None,
    in_dim: int = 4,
) -> Tuple[nn.Module, bool, str]:
    """Attempt torch.compile with a warmup probe and safe fallback on Windows/CPU."""
    if not hasattr(torch, "compile"):
        return model, False, "torch.compile unavailable in this PyTorch version"
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        model_on_dev = model.to(dev)
        compiled = torch.compile(model_on_dev)
        with torch.no_grad():
            _ = compiled(torch.zeros((2, in_dim), dtype=torch.float32, device=dev))
        return compiled, True, "compiled"
    except Exception as exc:
        return model.to(dev), False, f"fallback_eager: {type(exc).__name__}: {exc}"


def batched_infer_with_oom_recovery(
    model: nn.Module,
    coords: np.ndarray | torch.Tensor,
    device: torch.device,
    initial_batch_size: int = 131072,
    min_batch_size: int = 4096,
    use_amp: bool = False,
) -> Tuple[np.ndarray, Dict]:
    """Run batched forward inference on millions of points with CUDA OOM recovery."""
    model.eval()
    model.to(device)

    if isinstance(coords, np.ndarray):
        coords_cpu = torch.from_numpy(np.ascontiguousarray(coords, dtype=np.float32))
    else:
        coords_cpu = coords.detach().cpu().float().contiguous()

    if device.type == "cuda":
        coords_cpu = coords_cpu.pin_memory()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    n_total = coords_cpu.shape[0]
    batch_size = min(initial_batch_size, max(n_total, 1))
    outputs: List[np.ndarray] = []
    oom_recoveries = 0
    idx = 0

    t0 = time.perf_counter()
    with torch.no_grad():
        while idx < n_total:
            end = min(idx + batch_size, n_total)
            chunk = coords_cpu[idx:end].to(device, non_blocking=(device.type == "cuda"))
            try:
                if use_amp and device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        pred = model(chunk)
                else:
                    pred = model(chunk)
                outputs.append(pred.float().cpu().numpy())
                idx = end
            except torch.cuda.OutOfMemoryError:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                oom_recoveries += 1
                if batch_size <= min_batch_size:
                    raise RuntimeError(
                        f"CUDA OOM even at minimum batch size {min_batch_size}"
                    )
                batch_size = max(min_batch_size, batch_size // 2)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    else:
        peak_mb = 0.0

    elapsed = time.perf_counter() - t0
    result = np.vstack(outputs) if outputs else np.empty((0, 1), dtype=np.float32)
    stats = {
        "n_points": int(n_total),
        "device": str(device),
        "elapsed_s": float(elapsed),
        "throughput_pts_s": float(n_total / max(elapsed, 1e-9)),
        "final_batch_size": int(batch_size),
        "oom_recoveries": int(oom_recoveries),
        "peak_vram_mb": float(peak_mb),
        "amp_enabled": bool(use_amp and device.type == "cuda"),
    }
    return result, stats


def stochastic_collocation_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable[[torch.Tensor], torch.Tensor],
    sampler_fn: Callable[[int], torch.Tensor],
    total_points: int,
    micro_batch_size: int,
    device: torch.device,
    grad_clip: Optional[float] = 1.0,
) -> float:
    """Gradient-accumulated collocation step to fit large point clouds in 4 GB VRAM."""
    model.train()
    optimizer.zero_grad()
    n_steps = max(1, (total_points + micro_batch_size - 1) // micro_batch_size)
    total_loss_val = 0.0

    for step_idx in range(n_steps):
        cur_n = (
            total_points - step_idx * micro_batch_size
            if step_idx == n_steps - 1
            else micro_batch_size
        )
        batch = sampler_fn(cur_n).to(device)
        loss = loss_fn(batch) / n_steps
        loss.backward()
        total_loss_val += float(loss.detach().item())

    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return total_loss_val


def benchmark_inference_workloads(
    model: nn.Module,
    device: torch.device,
    workloads: Tuple[int, ...] = (10_000, 100_000, 500_000, 1_000_000),
    batch_size: int = 131072,
    use_amp: bool = False,
) -> List[Dict]:
    """Measure actual inference latency, throughput, and peak VRAM across workloads."""
    rng = np.random.default_rng(42)
    results: List[Dict] = []
    for n in workloads:
        pts = rng.uniform(-1.0, 1.0, size=(n, 4)).astype(np.float32)
        _, stats = batched_infer_with_oom_recovery(
            model, pts, device=device, initial_batch_size=batch_size, use_amp=use_amp
        )
        results.append(stats)
    return results
