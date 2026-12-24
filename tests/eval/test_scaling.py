"""Tests for the CER-vs-training-hours scaling result schema and report section."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from polyglot_tts.eval.cli import app as eval_app
from polyglot_tts.eval.report import check_report, render_report, write_report
from polyglot_tts.eval.scaling import ScalingPoint, load_scaling_points

FIXTURE_RESULTS = Path("tests/fixtures/results")
LANGS = ["pa", "ta", "bn", "ur", "fa", "uk", "vi", "ro"]


def copy_fixture_results(tmp_path: Path) -> Path:
    target = tmp_path / "results"
    shutil.copytree(FIXTURE_RESULTS, target)
    return target


def scaling_payload(
    results: Path,
    lang: str,
    hours: float,
    cer: float,
    *,
    steps: int = 6000,
    provider: str = "modal",
    gpu: str = "A100 40GB",
    cost_usd: float = 12.5,
) -> dict[str, Any]:
    summary = json.loads((results / "eval" / f"{lang}.json").read_text(encoding="utf-8"))
    summary["n_utts"] = 350
    summary["schema_version"] = 2
    summary["systems"]["ft"]["cer"] = cer
    summary["systems"]["ft"]["cer_ci95"] = [cer * 0.9, cer * 1.1]
    return {
        "schema_version": 1,
        "language": lang,
        "train_hours": float(hours),
        "steps": steps,
        "provider": provider,
        "gpu": gpu,
        "cost_usd": cost_usd,
        "eval_summary": summary,
    }


def add_scaling(
    results: Path,
    lang: str,
    hours: float,
    cer: float,
    *,
    filename: str | None = None,
    **kwargs: Any,
) -> Path:
    directory = results / "scaling"
    directory.mkdir(parents=True, exist_ok=True)
    label = str(int(hours)) if float(hours).is_integer() else str(hours)
    path = directory / (filename or f"{lang}-{label}h.json")
    path.write_text(
        json.dumps(scaling_payload(results, lang, hours, cer, **kwargs), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def test_scaling_schema_and_loader_validate_files(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    assert load_scaling_points(results) == {}
    add_scaling(results, "pa", 10.0, 0.12)
    points = load_scaling_points(results)
    assert set(points) == {"pa"}
    point = points["pa"][0][1]
    assert isinstance(point, ScalingPoint)
    assert point.language == "pa"
    assert point.train_hours == 10.0
    assert point.schema_version == 1
    assert point.eval_summary.systems["ft"].cer == pytest.approx(0.12)
    assert points["pa"][0][0].name == "pa-10h.json"


def test_scaling_loader_rejects_bad_files(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    bad_name = add_scaling(results, "pa", 10.0, 0.12, filename="pa-20h.json")
    with pytest.raises(ValueError, match="does not match"):
        load_scaling_points(results)
    bad_name.unlink()

    payload = scaling_payload(results, "pa", 10.0, 0.12)
    payload["eval_summary"]["lang"] = "ta"
    (results / "scaling" / "pa-10h.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="lang"):
        load_scaling_points(results)

    payload = scaling_payload(results, "pa", 10.0, 0.12)
    del payload["eval_summary"]["systems"]["ft"]
    (results / "scaling" / "pa-10h.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="ft"):
        load_scaling_points(results)

    payload = scaling_payload(results, "pa", 10.0, 0.12)
    payload["extra"] = True
    (results / "scaling" / "pa-10h.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        load_scaling_points(results)


def test_report_scaling_complete_has_table_curve_and_links(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    assert "CER vs training hours" not in render_report(results, scaling=True)
    for lang in LANGS:
        add_scaling(results, lang, 10.0, 0.120, steps=6000)
        add_scaling(results, lang, 20.0, 0.100, steps=12000, cost_usd=25.0)

    report = render_report(results, scaling=True)
    assert "## CER vs training hours" in report
    assert (
        "| Language | Hours | FT CER | Steps | Provider | GPU | Cost (USD) | Source |"
    ) in report
    assert (
        "| pa | 3 | 0.160 | 3000 | local | n/a | 0.00 | [eval/pa.json](eval/pa.json) (main run) |"
    ) in report
    assert (
        "| pa | 10 | 0.120 | 6000 | modal | A100 40GB | 12.50 | "
        "[scaling/pa-10h.json](scaling/pa-10h.json) |"
    ) in report
    assert (
        "| pa | 20 | 0.100 | 12000 | modal | A100 40GB | 25.00 | "
        "[scaling/pa-20h.json](scaling/pa-20h.json) |"
    ) in report
    assert "- pa: 3 h 0.160 (main run) \u2192 10 h 0.120 \u2192 20 h 0.100" in report
    assert "- ro: 3 h 0.265 (main run) \u2192 10 h 0.120 \u2192 20 h 0.100" in report
    assert report.index("| pa | 3 |") < report.index("| pa | 10 |") < report.index("| pa | 20 |")
    assert report.index("| pa | 20 |") < report.index("| ta | 3 |")

    # Explicit off is honoured; default auto-includes when scaling files exist.
    assert "CER vs training hours" not in render_report(results, scaling=False)
    assert "CER vs training hours" in render_report(results)


def test_report_scaling_partial_handles_missing_points_and_main_summary(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    add_scaling(results, "pa", 10.0, 0.120)
    add_scaling(results, "ta", 20.0, 0.100)
    (results / "eval" / "ta.json").unlink()

    report = render_report(results, scaling=True)
    section = report.split("## CER vs training hours", 1)[1].split("## Benchmarks", 1)[0]
    assert "- pa: 3 h 0.160 (main run) \u2192 10 h 0.120" in section
    assert "20 h" not in section.split("- pa: 3 h")[1].splitlines()[0]
    assert "- ta: 20 h 0.100" in section
    assert "| ta | 3 |" not in section
    assert "| ta | 20 | 0.100 |" in section
    for lang in ("bn", "ur", "fa", "uk", "vi", "ro"):
        assert f"| {lang} |" not in section
        assert f"- {lang}:" not in section


def test_report_scaling_check_covers_scaling_files(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    write_report(results)
    assert check_report(results) is True

    add_scaling(results, "pa", 10.0, 0.120)
    assert check_report(results) is False
    write_report(results)
    assert check_report(results) is True
    assert "CER vs training hours" in (results / "REPORT.md").read_text(encoding="utf-8")

    path = results / "scaling" / "pa-10h.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["eval_summary"]["systems"]["ft"]["cer"] = 0.05
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert check_report(results) is False
    assert check_report(results, scaling=True) is False


def test_report_cli_scaling_and_check(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    runner = CliRunner()
    plain = runner.invoke(eval_app, ["report", "--results", str(results)])
    assert plain.exit_code == 0, plain.output

    add_scaling(results, "pa", 10.0, 0.120)
    scaling = runner.invoke(eval_app, ["report", "--scaling", "--results", str(results)])
    assert scaling.exit_code == 0, scaling.output
    assert "CER vs training hours" in (results / "REPORT.md").read_text(encoding="utf-8")

    checked = runner.invoke(eval_app, ["report", "--check", "--results", str(results)])
    assert checked.exit_code == 0, checked.output
    assert "REPORT UP TO DATE" in checked.output

    checked_scaling = runner.invoke(
        eval_app, ["report", "--check", "--scaling", "--results", str(results)]
    )
    assert checked_scaling.exit_code == 0, checked_scaling.output

    path = results / "scaling" / "pa-10h.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["steps"] = 9999
    path.write_text(json.dumps(payload), encoding="utf-8")
    stale = runner.invoke(eval_app, ["report", "--check", "--results", str(results)])
    assert stale.exit_code == 1
    assert "REPORT STALE" in stale.output


def test_scaling_report_missing_files_renders_cleanly(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    output = render_report(results, scaling=True)
    assert "CER vs training hours" not in output
    assert "Curve" not in output
    write_report(results, scaling=True)
    assert check_report(results, scaling=True) is True


def _set_rule(path: Path, rule: int | str) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["eval_summary"]["repetition_stop"] = rule
    path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")


def test_report_refuses_points_with_different_stop_rules(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    old = [add_scaling(results, "pa", hours, 0.3) for hours in (1.0, 3.0)]
    assert "Repetition stop rule of every point: `2`." in render_report(results, scaling=True)
    _set_rule(old[1], 3)
    with pytest.raises(ValueError, match=r"repetition-stop rules .*rule 2: scaling/pa-1h.json"):
        render_report(results, scaling=True)
    _set_rule(old[0], 3)
    assert "Repetition stop rule of every point: `3`." in render_report(results, scaling=True)


def test_report_refuses_different_stop_rules_between_languages(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    for lang, rule in (("pa", 3), ("ta", "3@aligned80")):
        for hours in (1.0, 3.0):
            _set_rule(add_scaling(results, lang, hours, 0.3), rule)
    with pytest.raises(ValueError, match="repetition-stop rules"):
        render_report(results, scaling=True)


def test_report_compares_the_main_evaluation_rule_too(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    _set_rule(add_scaling(results, "pa", 1.0, 0.3), 3)
    with pytest.raises(ValueError, match="rule 2: eval/pa.json"):
        render_report(results, scaling=True)


def test_loader_accepts_hours_the_file_name_rounds(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    add_scaling(results, "pa", 6.121715, 0.3, filename=f"pa-{6.121715:g}h.json")
    assert load_scaling_points(results)["pa"][0][1].train_hours == 6.121715


def test_report_accepts_a_language_with_two_points_and_says_why(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    for lang in ("pa", "uk"):
        for hours in (1.0, 3.0):
            add_scaling(results, lang, hours, 0.3)
    add_scaling(results, "pa", 6.0, 0.2)
    report = render_report(results, scaling=True)
    notes = report.split("### Shorter curves", 1)[1].split("Scaling-point ASR", 1)[0]
    assert "- uk stops at 3 h" in notes and "Common Voice archive" in notes
    assert "- pa" not in notes


def test_report_refuses_one_recogniser_with_different_settings(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    paths = [add_scaling(results, "pa", hours, 0.3) for hours in (1.0, 3.0)]
    payload = json.loads(paths[1].read_text(encoding="utf-8"))
    payload["eval_summary"]["asr"]["revision"] = "another"
    paths[1].write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="mixes models or settings of recorded"):
        render_report(results, scaling=True)
