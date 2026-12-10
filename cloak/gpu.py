"""Whether this machine can run the any-cloth tracker."""

import functools
import importlib.util
from dataclasses import dataclass

TRACKER_BACKEND = "edgetam"
TRACKER_DEVICE = "cuda"
MIN_VRAM_GB = 4.0
NOT_INSTALLED = "GPU extras not installed (uv sync --extra gpu)"


@dataclass(frozen=True, slots=True)
class GpuInfo:
    available: bool
    name: str | None
    vram_gb: float
    capability: tuple[int, int] | None
    reason: str  # why it is not available, empty when it is


@functools.cache
def probe_gpu() -> GpuInfo:
    if importlib.util.find_spec("sam2") is None:
        return GpuInfo(False, None, 0.0, None, NOT_INSTALLED)
    try:
        import torch
    except ImportError:
        return GpuInfo(False, None, 0.0, None, NOT_INSTALLED)
    if not torch.cuda.is_available():
        return GpuInfo(False, None, 0.0, None, "No CUDA GPU found")
    name = torch.cuda.get_device_name(0)
    # torch leaves this function's return type unannotated.
    total = int(torch.cuda.get_device_properties(0).total_memory)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
    vram_gb = total / 1024**3
    capability = torch.cuda.get_device_capability(0)
    # Rounded because a 4 GB card reports slightly less than 4 GiB.
    if round(vram_gb, 1) < MIN_VRAM_GB:
        return GpuInfo(False, name, vram_gb, capability, "GPU has less than 4 GB")
    return GpuInfo(True, name, vram_gb, capability, "")


def gpu_memory_mb() -> float:
    """Memory held by tensors right now. Only valid after probe_gpu() reported a GPU."""
    import torch

    return torch.cuda.memory_allocated() / 1024**2
