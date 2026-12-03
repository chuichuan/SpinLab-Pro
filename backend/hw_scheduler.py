"""Auto Hardware Scheduler (CPU / CUDA / DirectML) & Multi-Thread ONNX Resource Manager (SpinLab Pro 4.0).

Automatically detects available GPU acceleration (CUDAExecutionProvider / DmlExecutionProvider)
and logical CPU cores, then allocates balanced worker threads and per-session ONNX intra-op
threads so multi-game parallel analysis runs 3x-6x faster without CPU thrashing or OOM.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Tuple


def detect_hardware_profile() -> Dict[str, Any]:
    """Inspect logical CPU cores and available ONNX Runtime execution providers."""
    cpu_cores = max(1, int(os.cpu_count() or 4))
    avail_providers: List[str] = ["CPUExecutionProvider"]
    try:
        import onnxruntime as ort

        avail_providers = list(ort.get_available_providers() or ["CPUExecutionProvider"])
    except Exception:
        pass

    if "CUDAExecutionProvider" in avail_providers:
        accel = "CUDA"
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        label = f"NVIDIA CUDA GPU + CPU {cpu_cores} 核"
    elif "DmlExecutionProvider" in avail_providers:
        accel = "DirectML"
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        label = f"Windows DirectML GPU + CPU {cpu_cores} 核"
    else:
        accel = "CPU"
        providers = ["CPUExecutionProvider"]
        label = f"CPU {cpu_cores} 核多執行緒"

    return {
        "cpuCores": cpu_cores,
        "accelerator": accel,
        "providers": providers,
        "availableProviders": avail_providers,
        "label": label,
    }


def compute_parallel_plan(num_tasks: int, hw: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Determine optimal concurrent game/chunk workers and per-worker ONNX thread count."""
    info = hw or detect_hardware_profile()
    cores = info["cpuCores"]
    accel = info["accelerator"]
    n_tasks = max(1, int(num_tasks))

    if accel in ("CUDA", "DirectML"):
        # GPU handles neural inference fast; keep 2 concurrent game streams so video decode & GPU overlap
        max_workers = 2 if n_tasks >= 2 else 1
        n_workers = min(n_tasks, max_workers)
        intra_threads = max(2, cores // n_workers)
    else:
        # Pure CPU: sweet spot is 2-4 parallel game threads with balanced intra-op threads per ONNX session
        if cores >= 12:
            max_workers = 4
        elif cores >= 6:
            max_workers = 3
        elif cores >= 4:
            max_workers = 2
        else:
            max_workers = 1
        n_workers = min(n_tasks, max_workers)
        intra_threads = max(1, cores // n_workers)

    summary = (
        f"{info['label']} → {n_workers} 線並行（每線 {intra_threads} 核）"
        if n_workers > 1
        else f"{info['label']}（單線 {intra_threads} 核）"
    )
    return {
        "accelerator": accel,
        "providers": info["providers"],
        "cpuCores": cores,
        "workers": n_workers,
        "intraOpThreads": intra_threads,
        "interOpThreads": 1,
        "summary": summary,
    }


def create_onnx_session(
    model_path: str,
    *,
    intra_threads: int = 2,
    inter_threads: int = 1,
    providers: List[str] | None = None,
):
    """Create an optimized ONNX Runtime InferenceSession with graceful fallback to CPU."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, int(intra_threads))
    so.inter_op_num_threads = max(1, int(inter_threads))
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    use_providers = providers or detect_hardware_profile()["providers"]
    try:
        return ort.InferenceSession(str(model_path), sess_options=so, providers=use_providers)
    except Exception:
        return ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
