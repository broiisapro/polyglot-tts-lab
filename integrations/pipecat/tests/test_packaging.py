"""Packaging, Python-version and documentation checks for the plugin."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

from packaging.specifiers import SpecifierSet

PACKAGE_DIR = Path(__file__).resolve().parents[1]
PLUGIN_DIR = PACKAGE_DIR / "src" / "pipecat_polyglot_tts"
DOCS = Path(__file__).resolve().parents[3] / "docs" / "integrations.md"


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


def test_integrations_docs_reflect_current_behaviour() -> None:
    text = DOCS.read_text(encoding="utf-8")
    assert "throwaway" not in text.lower()
    assert "synthesizes the accumulated text as one request" not in text
    assert "SentenceTokenizer" in text
    assert "unsupported languages pass through" in text.lower()
    assert "server queue is full" in text.lower()
    assert "pieces are sent in order" in text
    assert "split_text" in text
    assert "livekit.agents._exceptions" not in text
