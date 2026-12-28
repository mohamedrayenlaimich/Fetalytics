"""Fail-closed preflight checks that block unsafe local training runs.

Fetalytics training materializes hundreds of ultrasound frames and trains three
models in one process. That is safe on a cloud GPU runtime (e.g. Colab T4) but
can exhaust RAM or crash a low-memory laptop. Keep this module free of model
imports so it stays light.
"""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from typing import Optional

MIN_TOTAL_RAM_GB = 10.0
MIN_AVAILABLE_RAM_GB = 1.0
DEFAULT_DEVICE = "auto"


class TrainingEnvironmentError(RuntimeError):
    """Raised when the host cannot safely run training."""


@dataclass(frozen=True)
class SystemMemory:
    total_gb: float
    available_gb: float


def get_system_memory() -> Optional[SystemMemory]:
    """Return total/available physical RAM in GB, or None if it cannot be read."""
    if os.name == "nt":
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        try:
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return SystemMemory(
                    total_gb=status.ullTotalPhys / (1024**3),
                    available_gb=status.ullAvailPhys / (1024**3),
                )
        except Exception:
            return None
        return None

    try:
        info: dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                key, _, rest = line.partition(":")
                parts = rest.strip().split()
                if parts and parts[0].isdigit():
                    info[key.strip()] = int(parts[0])
        total_kb = info.get("MemTotal", 0)
        avail_kb = info.get("MemAvailable", info.get("MemFree", 0))
        if total_kb > 0:
            return SystemMemory(
                total_gb=total_kb / (1024**2),
                available_gb=avail_kb / (1024**2),
            )
    except OSError:
        return None
    return None


def check_training_environment(
    requested_device: str = DEFAULT_DEVICE,
    *,
    allow_cpu: bool = False,
    allow_low_memory: bool = False,
    min_total_ram_gb: float = MIN_TOTAL_RAM_GB,
    min_available_ram_gb: float = MIN_AVAILABLE_RAM_GB,
    cuda_available: Optional[bool] = None,
    memory: Optional[SystemMemory] = None,
) -> str:
    """Validate that training may start and return the resolved device ('cpu'/'cuda').

    Local CPU training is refused unless ``allow_cpu=True``. Hosts below the RAM
    thresholds are refused unless ``allow_low_memory=True``.
    """
    device_name = (requested_device or DEFAULT_DEVICE).strip().lower()
    if device_name not in {"auto", "cpu", "cuda"}:
        raise ValueError("device_name must be one of: auto, cpu, cuda.")

    if cuda_available is None:
        import torch

        cuda_available = bool(torch.cuda.is_available())

    if device_name == "cuda" and not cuda_available:
        raise TrainingEnvironmentError(
            "CUDA was requested, but no CUDA-capable PyTorch device is available. "
            "Train on a Colab T4 GPU (see TRAINING.md)."
        )

    resolved = "cuda" if (device_name in {"auto", "cuda"} and cuda_available) else "cpu"
    if resolved == "cpu" and not allow_cpu:
        raise TrainingEnvironmentError(
            "Refusing to start CPU training by default. This guard prevents accidental "
            "local runs that can exhaust RAM or overheat low-memory laptops. "
            "Train on a free Colab T4 GPU (see TRAINING.md), or pass --allow-cpu "
            "explicitly if you accept the risk."
        )

    if not allow_low_memory:
        mem = memory if memory is not None else get_system_memory()
        if mem is not None:
            if mem.total_gb < min_total_ram_gb:
                raise TrainingEnvironmentError(
                    f"Refusing to start training: total system RAM is {mem.total_gb:.2f} GB "
                    f"(minimum {min_total_ram_gb:.1f} GB). Use a Colab T4 GPU (see TRAINING.md) "
                    "or pass --allow-low-memory to override."
                )
            if mem.available_gb < min_available_ram_gb:
                raise TrainingEnvironmentError(
                    f"Refusing to start training: only {mem.available_gb:.2f} GB RAM is available "
                    f"(minimum {min_available_ram_gb:.1f} GB). Close memory-heavy applications or use "
                    "Colab (see TRAINING.md); pass --allow-low-memory to override."
                )

    return resolved
