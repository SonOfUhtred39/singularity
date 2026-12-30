"""How busy the host is. Systems race the clock, so a busy host can cost them points."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path


def cpu_times() -> tuple[int, int]:
    """Processor time so far, summed over all cores: (idle, total)."""
    if os.name == "nt":
        idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
        ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
        return idle.value, kernel.value + user.value  # kernel time includes idle time
    fields = [int(v) for v in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:9]]
    return fields[3] + fields[4], sum(fields)


def load_since(start: tuple[int, int]) -> float:
    """Share of the processor in use since `start`, from 0 to 1, this experiment's own work included."""
    idle, total = (now - then for now, then in zip(cpu_times(), start))
    return round(1 - idle / total, 2) if total else 0.0
