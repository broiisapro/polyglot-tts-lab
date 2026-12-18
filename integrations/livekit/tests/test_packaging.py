"""Packaging, Python-version and public LiveKit API checks for the plugin."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import livekit.agents
from livekit.plugins import polyglot
from packaging.specifiers import SpecifierSet

PACKAGE_DIR = Path(__file__).resolve().parents[1]
PLUGIN_DIR = PACKAGE_DIR / "src" / "livekit" / "plugins" / "polyglot"


def _lock_requires_python() -> str:
    lock = (PACKAGE_DIR / "uv.lock").read_text(encoding="utf-8")
    match = re.search(r'^requires-python = "([^"]+)"', lock, re.MULTILINE)
    assert match is not None
    return match.group(1)


def test_py_typed_marker_is_shipped() -> None:
    assert (PLUGIN_DIR / "py.typed").is_file()


def test_pyproject_and_lock_allow_python_3_13() -> None:
    data = tomllib.loads((PACKAGE_DIR / "pyproject.toml").read_text(encoding="utf-8"))
    spec = SpecifierSet(data["project"]["requires-python"])
    assert spec.contains("3.12")
    assert spec.contains("3.13")
    lock_spec = SpecifierSet(_lock_requires_python())
    assert lock_spec.contains("3.12")
    assert lock_spec.contains("3.13")


def test_plugin_registers_with_livekit_and_uses_public_imports() -> None:
    registered = [
        plugin
        for plugin in livekit.agents.Plugin.registered_plugins
        if plugin.package == polyglot.__package__ and plugin.title == polyglot.__name__
    ]
    assert len(registered) == 1
    assert registered[0].version == polyglot.__version__

    source = (PLUGIN_DIR / "tts.py").read_text(encoding="utf-8")
    assert "livekit.agents._exceptions" not in source
    for name in (
        "APIError",
        "APIConnectionError",
        "APITimeoutError",
        "APIConnectOptions",
        "DEFAULT_API_CONNECT_OPTIONS",
    ):
        assert hasattr(livekit.agents, name)
