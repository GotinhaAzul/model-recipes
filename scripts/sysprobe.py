"""Host probes that degrade instead of crashing.

llama.cpp itself is portable; the measurement layer should not be the reason
someone cannot run a recipe. Every function here returns ``None`` when the
metric is unavailable on this machine (no NVIDIA driver, no ``/proc``, no
lm-sensors), so a benchmark still reports tokens per second on an AMD, Apple
or CPU-only box instead of dying before it starts.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess


def _out(cmd: list[str], timeout: float = 5) -> str | None:
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def have(cmd: str) -> bool:
    return shutil.which(cmd) is not None


def gpu_stats() -> tuple[int, int, float] | None:
    """``(used_mib, free_mib, temp_c)`` from nvidia-smi, or ``None``.

    AMD and Apple GPUs expose no equivalent that is stable across drivers, so
    they report ``None`` rather than a wrong number.
    """
    raw = _out(["nvidia-smi", "--query-gpu=memory.used,memory.free,temperature.gpu",
                "--format=csv,noheader,nounits"])
    if not raw:
        return None
    first = raw.splitlines()[0]
    try:
        used, free, temp = (part.strip() for part in first.split(","))
        return int(used), int(free), float(temp)
    except (ValueError, IndexError):
        return None


def gpu_proc_mib(pid: int) -> int | None:
    """VRAM held by one process, when the driver can attribute it."""
    raw = _out(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits"])
    if not raw:
        return None
    for line in raw.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 2 and parts[0] == str(pid):
            try:
                return int(parts[1])
            except ValueError:
                return None
    return None


def proc_mem(pid: int) -> tuple[int | None, int | None]:
    """``(rss_mib, swap_mib)``; swap stays ``None`` where the OS has no counter."""
    rss = swap = None
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) // 1024
                elif line.startswith("VmSwap:"):
                    swap = int(line.split()[1]) // 1024
        return rss, swap
    except OSError:
        pass
    raw = _out(["ps", "-o", "rss=", "-p", str(pid)])
    if raw:
        try:
            rss = int(raw.split()[0]) // 1024
        except (ValueError, IndexError):
            pass
    return rss, swap


def cpu_temp() -> float | None:
    """Package temperature from ``sensors -j`` when lm-sensors is installed.

    The chip name differs per vendor (``k10temp-pci-00c3`` on this Ryzen,
    ``coretemp-isa-0000`` on Intel, absent on macOS), so scan every device for
    a ``Tctl``/``Package id 0``/``Tdie`` reading instead of hardcoding one.
    """
    if not have("sensors"):
        return None
    raw = _out(["sensors", "-j"])
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    for chip in data.values():
        if not isinstance(chip, dict):
            continue
        for label, fields in chip.items():
            if not isinstance(fields, dict):
                continue
            if label in ("Tctl", "Tdie", "Package id 0", "CPU", "Physical id 0"):
                for key, value in fields.items():
                    if key.endswith("_input") and isinstance(value, (int, float)):
                        return float(value)
    return None


def describe() -> str:
    """One line describing what this host can and cannot measure."""
    bits = []
    gpu = gpu_stats()
    if gpu:
        bits.append(f"nvidia-smi ok ({gpu[0]}+{gpu[1]} MiB, {gpu[2]:.0f} C)")
    else:
        bits.append("no NVIDIA memory readings (VRAM checks disabled)")
    bits.append("procfs ok" if os.path.isdir("/proc") else "no /proc (RSS via ps)")
    bits.append("sensors ok" if have("sensors") else "no lm-sensors (CPU temp off)")
    return "; ".join(bits)
