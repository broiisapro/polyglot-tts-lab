"""`ptl doctor`: environment, device, disk and cache report.

Every value that depends on the machine is read at runtime (the chip string
comes from `sysctl -n machdep.cpu.brand_string`, the GPU core count from
`system_profiler`). Nothing is hard-coded, so the report stays correct on a
different Mac.
"""

from __future__ import annotations

import platform
import re
import shutil
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from polyglot_tts.config import (
    DEFAULT_ECAPA_REPO,
    DEFAULT_ECAPA_REVISION,
    DEFAULT_UTMOS_HUB_TAG,
    DEFAULT_WAVLM_REPO,
    DEFAULT_WAVLM_REVISION,
    DEFAULT_WHISPER_REPO,
    DEFAULT_WHISPER_REVISION,
    ModelConfig,
)
from polyglot_tts.model.loader import available_devices, missing_model_files

RunCommand = Callable[[Sequence[str]], str | None]
DiskUsage = Callable[[Path], Any]
DeviceProbe = Callable[[str], bool]

CHIP_COMMAND: tuple[str, ...] = ("sysctl", "-n", "machdep.cpu.brand_string")
GPU_COMMAND: tuple[str, ...] = ("system_profiler", "SPDisplaysDataType")
GPU_CORES_PATTERN = re.compile(r"Total Number of Cores:\s*(\d+)")
UTMOS_CHECKPOINT = "utmos22_strong_step7459_v1.pt"

WHISPER_CACHE_FILES: tuple[str, ...] = ("config.json", "weights.npz")
WAVLM_CACHE_FILES: tuple[str, ...] = ("config.json", "pytorch_model.bin")
ECAPA_CACHE_FILES: tuple[str, ...] = ("hyperparams.yaml", "embedding_model.ckpt")


@dataclass(frozen=True)
class DoctorReport:
    """One line per fact, plus the cache booleans and the overall verdict."""

    python: str
    torch: str
    device: str
    chip: str
    gpu_cores: int | None
    free_disk_gb: float
    hf_cache: str
    cached: dict[str, bool]
    ok: bool
    device_ok: bool = True


def run_text(command: Sequence[str]) -> str | None:
    """Run a command and return stdout, or None when it is unavailable."""
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout


def chip_name(run: RunCommand = run_text) -> str:
    """The CPU brand string from sysctl; never hard-coded."""
    output = run(CHIP_COMMAND)
    if not output:
        return "unknown"
    first = output.strip().splitlines()[0].strip()
    return first or "unknown"


def gpu_cores(run: RunCommand = run_text) -> int | None:
    """The GPU core count reported by `system_profiler`, if present."""
    output = run(GPU_COMMAND)
    if not output:
        return None
    match = GPU_CORES_PATTERN.search(output)
    if match is None:
        return None
    return int(match.group(1))


def free_disk_gb(usage: DiskUsage = shutil.disk_usage, path: Path | None = None) -> float:
    """Free space on the volume holding the current working directory."""
    target = Path.cwd() if path is None else path
    free_bytes = float(usage(target).free)
    return round(free_bytes / 1_000_000_000, 1)


def hf_cache_dir() -> str:
    from huggingface_hub.constants import HF_HUB_CACHE

    return str(HF_HUB_CACHE)


def _hf_file_cached(repo: str, filename: str, revision: str) -> bool:
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(repo, filename, revision=revision), str)


def _hf_files_cached(repo: str, filenames: Sequence[str], revision: str) -> bool:
    return all(_hf_file_cached(repo, filename, revision) for filename in filenames)


def utmos_cached(hub_dir: Path | None = None) -> bool:
    """Whether the UTMOS hub tag and its checkpoint are already cached.

    `torch.hub.get_dir()` already points at the hub directory (for example
    `~/.cache/torch/hub`), so the tag directory and `checkpoints/` live
    directly under it.
    """
    home = Path(hub_dir) if hub_dir is not None else Path(torch.hub.get_dir())
    owner, _, name = DEFAULT_UTMOS_HUB_TAG.partition("/")
    repo_dir = home / f"{owner}_{name.replace(':', '_')}"
    checkpoint = home / "checkpoints" / UTMOS_CHECKPOINT
    return repo_dir.is_dir() or checkpoint.is_file()


def probe_device(device: str) -> bool:
    """Run a small tensor op on ``device`` and report whether it succeeds."""
    try:
        with torch.no_grad():
            tensor = torch.ones((4, 4), dtype=torch.float32, device=device)
            product = tensor @ tensor
            return bool(torch.isfinite(product).all().item()) and float(product[0, 0].item()) == 4.0
    except Exception:  # noqa: BLE001 - any device failure means doctor fails
        return False


def build_report(
    model_config: ModelConfig,
    *,
    run: RunCommand = run_text,
    usage: DiskUsage = shutil.disk_usage,
    cache_dir: str | Path | None = None,
    hub_dir: Path | None = None,
    devices: list[str] | None = None,
    probe: DeviceProbe = probe_device,
) -> DoctorReport:
    """Collect the doctor facts; all machine-dependent probes are injectable."""
    available = available_devices() if devices is None else devices
    allowed = [device for device in model_config.devices if device in available]
    selected = allowed[0] if allowed else "cpu"
    device_ok = bool(allowed) and probe(selected)
    cached = {
        "model_files": not missing_model_files(model_config, cache_dir=cache_dir),
        "whisper": _hf_files_cached(
            DEFAULT_WHISPER_REPO, WHISPER_CACHE_FILES, DEFAULT_WHISPER_REVISION
        ),
        "wavlm": _hf_files_cached(DEFAULT_WAVLM_REPO, WAVLM_CACHE_FILES, DEFAULT_WAVLM_REVISION),
        "ecapa": _hf_files_cached(DEFAULT_ECAPA_REPO, ECAPA_CACHE_FILES, DEFAULT_ECAPA_REVISION),
        "utmos": utmos_cached(hub_dir),
    }
    return DoctorReport(
        python=platform.python_version(),
        torch=str(torch.__version__),
        device=selected,
        chip=chip_name(run),
        gpu_cores=gpu_cores(run),
        free_disk_gb=free_disk_gb(usage),
        hf_cache=hf_cache_dir(),
        cached=cached,
        ok=device_ok,
        device_ok=device_ok,
    )


def render_report(report: DoctorReport) -> str:
    """The exact doctor output, ending with `DOCTOR OK`."""
    lines = [
        f"python: {report.python}",
        f"torch: {report.torch}",
        f"device: {report.device}",
        f"chip: {report.chip}",
        f"gpu_cores: {report.gpu_cores if report.gpu_cores is not None else 'n/a'}",
        f"free_disk_gb: {report.free_disk_gb}",
        f"hf_cache: {report.hf_cache}",
    ]
    for name, present in report.cached.items():
        lines.append(f"cached_{name}: {'yes' if present else 'no'}")
    lines.append("DOCTOR OK" if report.ok and report.device_ok else "DOCTOR FAIL")
    return "\n".join(lines)
