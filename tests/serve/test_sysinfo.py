"""Portability tests for the runtime machine facts.

Every probe is faked at its seam (``platform.system`` and the two
subprocess readers), so these tests exercise the macOS and non-macOS paths on
any platform and never shell out.
"""

from __future__ import annotations

import os
import platform
from collections.abc import Iterator

import pytest

from polyglot_tts.serve import sysinfo

CACHED = (sysinfo.chip, sysinfo.chip_slug, sysinfo.memory_gb, sysinfo.gpu_cores)


@pytest.fixture(autouse=True)
def _clear_caches() -> Iterator[None]:
    for func in CACHED:
        func.cache_clear()
    yield
    for func in CACHED:
        func.cache_clear()


def test_chip_reads_the_macos_brand_string(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(sysinfo, "_first_line", lambda command, *, timeout: "Apple M9 Pro")
    assert sysinfo.chip() == "Apple M9 Pro"


def test_chip_falls_back_off_macos(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "processor", lambda: "")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    assert sysinfo.chip() == "x86_64"


def test_chip_slug_is_filename_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sysinfo, "chip", lambda: "Apple M5")
    assert sysinfo.chip_slug() == "apple-m5"


def test_memory_gb_reads_sysctl_on_macos(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(sysinfo, "_first_line", lambda command, *, timeout: "34359738368")
    assert sysinfo.memory_gb() == 32


def test_memory_gb_falls_back_to_sysconf_off_macos(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    assert sysinfo.memory_gb() > 0


def test_memory_gb_is_zero_when_sysconf_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Linux")

    def no_sysconf(name: str) -> int:
        raise ValueError(f"unrecognized: {name}")

    monkeypatch.setattr(os, "sysconf", no_sysconf)
    assert sysinfo.memory_gb() == 0


def test_gpu_cores_parses_system_profiler(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(
        sysinfo,
        "_system_profiler_output",
        lambda: "Graphics/Displays:\n  Apple M5:\n    Total Number of Cores: 10\n",
    )
    assert sysinfo.gpu_cores() == 10


def test_gpu_cores_is_none_off_macos(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        sysinfo,
        "_system_profiler_output",
        lambda: pytest.fail("system_profiler must not run off macOS"),
    )
    assert sysinfo.gpu_cores() is None


def test_gpu_cores_is_none_without_the_profiler_field(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(sysinfo, "_system_profiler_output", lambda: "Graphics/Displays:\n")
    assert sysinfo.gpu_cores() is None


def test_os_version_prefers_macos(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "mac_ver", lambda: ("27.0.1", ("", "", ""), ""))
    assert sysinfo.os_version() == "macOS 27.0.1"


def test_os_version_falls_back_to_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "mac_ver", lambda: ("", ("", "", ""), ""))
    monkeypatch.setattr(platform, "platform", lambda: "Linux-6.8.0-x86_64")
    assert sysinfo.os_version() == "Linux-6.8.0-x86_64"
