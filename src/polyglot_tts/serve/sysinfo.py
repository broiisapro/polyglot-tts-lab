"""Runtime machine facts used by ``/healthz`` and the benchmark.

Nothing here is hard-coded: on macOS the chip string comes from ``sysctl
machdep.cpu.brand_string``, the GPU core count from ``system_profiler
SPDisplaysDataType`` and the memory size from ``sysctl hw.memsize``. Off macOS
the chip falls back to ``platform.processor()``/``machine()`` and the memory
comes from ``os.sysconf``. Every helper degrades gracefully so the HTTP layer
keeps working in CI containers.
"""

from __future__ import annotations

import functools
import os
import platform
import re
import subprocess

_SYSCTL_TIMEOUT_S = 10.0
_SYSTEM_PROFILER_TIMEOUT_S = 30.0


def _is_macos() -> bool:
    return platform.system() == "Darwin"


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
    if _is_macos():
        brand = _first_line(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=_SYSCTL_TIMEOUT_S)
        if brand:
            return brand
    return platform.processor() or platform.machine() or "unknown"


@functools.lru_cache(maxsize=1)
def chip_slug() -> str:
    """A filename-safe slug for the chip, e.g. ``Apple M5`` -> ``apple-m5``."""
    slug = re.sub(r"[^a-z0-9]+", "-", chip().lower()).strip("-")
    return slug or "unknown"


def _sysconf_memory_gb() -> int:
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30)
    except (OSError, ValueError):
        return 0


@functools.lru_cache(maxsize=1)
def memory_gb() -> int:
    """Total physical memory in GiB, or 0 when it cannot be read."""
    if _is_macos():
        raw = _first_line(["sysctl", "-n", "hw.memsize"], timeout=_SYSCTL_TIMEOUT_S)
        if raw is not None:
            try:
                return round(int(raw) / 2**30)
            except ValueError:
                pass
    return _sysconf_memory_gb()


def _system_profiler_output() -> str | None:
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
    return completed.stdout


@functools.lru_cache(maxsize=1)
def gpu_cores() -> int | None:
    """GPU core count from system_profiler on macOS; ``None`` elsewhere."""
    if not _is_macos():
        return None
    output = _system_profiler_output()
    if output is None:
        return None
    for line in output.splitlines():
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
