"""Tests with real weights start only when they are asked for."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("options", "outcome"),
    [
        ([], "1 passed, 1 skipped"),
        (["-k", "weights"], "1 skipped, 1 deselected"),
        (["-m", "not model and not slow"], "1 passed, 1 deselected"),
        (["-m", "model"], "1 passed, 1 deselected"),
        (["-m", "model or slow"], "1 passed, 1 deselected"),
    ],
)
def test_only_the_model_marker_starts_them(
    tmp_path: Path, options: list[str], outcome: str
) -> None:
    shutil.copy(Path(__file__).with_name("conftest.py"), tmp_path)
    (tmp_path / "pytest.ini").write_text("[pytest]\nmarkers =\n    model\n    slow\n")
    (tmp_path / "test_sample.py").write_text(
        "import pytest\n\n\n"
        "@pytest.mark.model\ndef test_weights():\n    pass\n\n\n"
        "def test_plain():\n    pass\n"
    )
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-rs", "-p", "no:cacheprovider", *options],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert outcome in done.stdout, done.stdout + done.stderr
    assert ("pytest -m model" in done.stdout) == ("skipped" in outcome)
