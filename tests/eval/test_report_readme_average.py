"""README check default and per-system averages in the report (E23 review)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from polyglot_tts.eval.cli import app as eval_app
from polyglot_tts.eval.report import render_readme_block, render_report, write_report
from tests.eval.test_report import copy_fixture_results, write_readme

FIXTURE_RESULTS = Path("tests/fixtures/results")


def test_report_check_alone_checks_sibling_readme_when_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from polyglot_tts.cli import app as root_app

    results = copy_fixture_results(tmp_path)
    readme = write_readme(tmp_path)
    runner = CliRunner()

    # Report only (no README flag) writes REPORT.md; README still stale.
    result = runner.invoke(eval_app, ["report", "--results", str(results)])
    assert result.exit_code == 0, result.output
    result = runner.invoke(eval_app, ["report", "--check", "--results", str(results)])
    assert result.exit_code == 1
    assert "REPORT UP TO DATE" in result.output
    assert "README STALE" in result.output

    # Fill README explicitly; then --check alone checks both report and README.
    result = runner.invoke(eval_app, ["report", "--readme", str(readme), "--results", str(results)])
    assert result.exit_code == 0, result.output
    result = runner.invoke(eval_app, ["report", "--check", "--results", str(results)])
    assert result.exit_code == 0, result.output
    assert "README UP TO DATE" in result.output

    # Default root command resolves results/ sibling README.md too.
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(root_app, ["report"])
    assert result.exit_code == 0, result.output
    result = runner.invoke(root_app, ["report", "--check"])
    assert result.exit_code == 0, result.output
    assert "README UP TO DATE" in result.output
    readme.write_text(
        readme.read_text(encoding="utf-8").replace("GATE PASS", "GATE FAIL"),
        encoding="utf-8",
    )
    result = runner.invoke(root_app, ["report", "--check"])
    assert result.exit_code == 1
    assert "README STALE" in result.output

    # Without a sibling README, --check alone still passes on REPORT.md only.
    (tmp_path / "README.md").unlink()
    result = runner.invoke(eval_app, ["report", "--check", "--results", str(results)])
    assert result.exit_code == 0, result.output
    assert "README" not in result.output


def test_report_and_readme_average_columns_separate_base_and_ft(tmp_path: Path) -> None:
    # Non-fixture values make the mixed-average bug obvious.
    results = copy_fixture_results(tmp_path)
    for path in (results / "eval").glob("*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["systems"]["base"]["sim_wavlm"] = 1.0
        payload["systems"]["ft"]["sim_wavlm"] = 0.0
        payload["systems"]["base"]["sim_ecapa"] = 0.8
        payload["systems"]["ft"]["sim_ecapa"] = 0.2
        payload["systems"]["base"]["utmos"] = 4.0
        payload["systems"]["ft"]["utmos"] = 2.0
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_report(results)
    report = render_report(results)
    average = next(line for line in report.splitlines() if line.startswith("| **Average (8)** |"))
    assert "| 1.000 \u2192 0.000 | 0.800 \u2192 0.200 | 4.00 \u2192 2.00 |" in average
    block = render_readme_block(results)
    readme_average = next(
        line for line in block.splitlines() if line.startswith("| **Average (8)** |")
    )
    assert readme_average == (
        "| **Average (8)** | 0.135 | 0.830 | 0.212 | -74.4% | "
        "1.000 \u2192 0.000 | 0.800 \u2192 0.200 | 4.00 \u2192 2.00 |"
    )
