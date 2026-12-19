"""The quality gate requires all eight complete language summaries."""

from __future__ import annotations

import json
from pathlib import Path

from polyglot_tts.config import LANGUAGES
from polyglot_tts.eval.report import gate_report
from tests.eval.test_report import copy_fixture_results


def test_gate_fails_when_a_language_is_missing(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    (results / "eval" / "vi.json").unlink()
    (results / "eval" / "ro.json").unlink()
    result = gate_report(results)
    assert result.total == 8
    assert result.improved == 6
    assert result.passed is False
    line = result.line()
    assert line.startswith("GATE FAIL improved=6/8")
    assert "missing=ro,vi" in line


def test_gate_fails_cleanly_on_empty_results(tmp_path: Path) -> None:
    empty = tmp_path / "empty-results"
    empty.mkdir()
    result = gate_report(empty)
    assert result.total == 8
    assert result.improved == 0
    assert result.passed is False
    line = result.line()
    assert line.startswith("GATE FAIL improved=0/8")
    assert "missing=" in line
    for lang in LANGUAGES:
        assert lang in line


def test_gate_fails_when_a_required_system_is_missing(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    path = results / "eval" / "pa.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    del payload["systems"]["ft"]
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    result = gate_report(results)
    assert result.total == 8
    assert result.improved == 7
    assert result.passed is False
    line = result.line()
    assert line.startswith("GATE FAIL improved=7/8")
    assert "invalid=pa:ft" in line

    path = results / "eval" / "ta.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    del payload["systems"]["gt"]
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    result = gate_report(results)
    assert result.improved == 6
    assert result.passed is False
    assert "invalid=pa:ft,ta:gt" in result.line()


def test_gate_fails_on_unexpected_language_summary(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    path = results / "eval" / "pa.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["lang"] = "xx"
    (results / "eval" / "xx.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    path.unlink()
    result = gate_report(results)
    assert result.total == 8
    assert result.passed is False
    assert "missing=pa" in result.line()
    assert "unexpected=xx" in result.line()
