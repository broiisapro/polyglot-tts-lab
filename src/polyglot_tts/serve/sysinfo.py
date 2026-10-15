"""Runtime machine facts used by ``/healthz`` and the benchmark.

Nothing here is hard-coded: the chip string comes from ``sysctl
machdep.cpu.brand_string`` at call time, the GPU core count from
``system_profiler SPDisplaysDataType``, and the memory size from
``sysctl hw.memsize``. Every helper degrades gracefully on non-macOS
systems so the HTTP layer keeps working in CI containers.
"""

from __future__ import annotations

import functools
import platform
import re
import subprocess

_SYSCTL_TIMEOUT_S = 10.0
_SYSTEM_PROFILER_TIMEOUT_S = 30.0


def _first_line(command: list[str], *, timeout: float) -> str | None:
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    line = completed.stdout.strip().splitlines()
    return line[0] if line else None


@functools.lru_cache(maxsize=1)
def chip() -> str:
    """The CPU brand string, read at runtime; never hard-coded."""
    brand = _first_line(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=_SYSCTL_TIMEOUT_S)
    if brand:
        return brand
    return platform.processor() or platform.machine() or "unknown"


@functools.lru_cache(maxsize=1)
def chip_slug() -> str:
    """A filename-safe slug for the chip, e.g. ``Apple M5`` -> ``apple-m5``."""
    slug = re.sub(r"[^a-z0-9]+", "-", chip().lower()).strip("-")
    return slug or "unknown"


@functools.lru_cache(maxsize=1)
def memory_gb() -> int:
    """Total physical memory in GiB, or 0 when it cannot be read."""
    raw = _first_line(["sysctl", "-n", "hw.memsize"], timeout=_SYSCTL_TIMEOUT_S)
    if raw is None:
        return 0
    try:
        return round(int(raw) / 2**30)
    except ValueError:
        return 0


@functools.lru_cache(maxsize=1)
def gpu_cores() -> int | None:
    """GPU core count from system_profiler, or ``None`` when unavailable."""
    try:
        completed = subprocess.run(
            ["system_profiler", "SPDisplaysDataType"],
            capture_output=True,
            text=True,
            timeout=_SYSTEM_PROFILER_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    for line in completed.stdout.splitlines():
        if "Total Number of Cores" in line:
            digits = re.findall(r"\d+", line)
            if digits:
                return int(digits[0])
    return None


def os_version() -> str:
    """A human-readable OS string, e.g. ``macOS 27.0.1``."""
    mac_version = platform.mac_ver()[0]
    if mac_version:
        return f"macOS {mac_version}"
    return platform.platform()
