"""Tests for the report renderer, its check and the quality gate."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from polyglot_tts.eval.cli import app as eval_app
from polyglot_tts.eval.report import (
    SUSPICIOUS,
    check_report,
    gate_report,
    render_report,
    write_report,
)

FIXTURE_RESULTS = Path("tests/fixtures/results")
LANGS = ["pa", "ta", "bn", "ur", "fa", "uk", "vi", "ro"]


def copy_fixture_results(tmp_path: Path) -> Path:
    target = tmp_path / "results"
    shutil.copytree(FIXTURE_RESULTS, target)
    return target


def patch_summary(results_dir: Path, lang: str, patch: dict[str, Any]) -> None:
    path = results_dir / "eval" / f"{lang}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    for key, value in patch.items():
        if key in ("gt", "base", "ft"):
            payload["systems"][key].update(value)
        else:
            payload[key] = value
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def set_cer(results_dir: Path, base: float, ft_by_lang: dict[str, float], gt: float = 0.1) -> None:
    for lang in LANGS:
        patch_summary(
            results_dir,
            lang,
            {
                "gt": {"cer": gt, "cer_ci95": [gt * 0.9, gt * 1.1]},
                "base": {"cer": base, "cer_ci95": [base * 0.9, base * 1.1]},
                "ft": {
                    "cer": ft_by_lang[lang],
                    "cer_ci95": [ft_by_lang[lang] * 0.9, ft_by_lang[lang] * 1.1],
                },
            },
        )


def test_ft_below_gt_cer_is_flagged(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    payload = json.loads((results / "eval" / "pa.json").read_text(encoding="utf-8"))
    ft_cer = payload["systems"]["gt"]["cer"] - 0.05
    patch_summary(results, "pa", {"ft": {"cer": ft_cer, "cer_ci95": [ft_cer, ft_cer]}})

    report = render_report(results)
    rows = {
        lang: [line for line in report.splitlines() if line.startswith(f"| {lang} ")]
        for lang in LANGS
    }
    assert rows["pa"] and SUSPICIOUS in rows["pa"][0]
    assert rows["ta"] and SUSPICIOUS not in rows["ta"][0]


def test_report_content(tmp_path: Path) -> None:
    report = render_report(FIXTURE_RESULTS)

    assert "# Polyglot TTS Lab \u2014 Results" in report
    assert "| **Average (8)** |" in report
    for lang in LANGS:
        assert f"| {lang} |" in report
    assert "| pa | fleurs-train |" in report
    assert "| uk | cv-scs-27.0 |" in report
    assert "Apple M5" in report
    assert "torch 2.6.0" in report
    assert "RTF p50" in report
    assert "Streamed watermark detection rate: 0.95" in report
    assert "ResembleAI/chatterbox" in report
    assert "microsoft/wavlm-base-plus-sv" in report
    assert "speechbrain/spkrec-ecapa-voxceleb" in report
    assert "tarepan/SpeechMOS:v1.2.0" in report
    assert "`fixture`" in report
    assert "English" in report and "UTMOS" in report
    assert "Seed-TTS-eval" in report


def test_report_is_deterministic_and_carries_no_timestamps(tmp_path: Path) -> None:
    first = render_report(FIXTURE_RESULTS)
    second = render_report(FIXTURE_RESULTS)
    assert first == second
    assert "2026-01-01" not in first
    assert "created_at" not in first


def test_write_and_check_round_trip(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    report_path = write_report(results)
    assert report_path.is_file()
    assert check_report(results) is True

    report_path.write_text(report_path.read_text(encoding="utf-8") + "stale\n", encoding="utf-8")
    assert check_report(results) is False

    assert check_report(tmp_path / "nowhere") is False


def test_gate_passes_on_the_fixture_results() -> None:
    result = gate_report(FIXTURE_RESULTS)
    assert result.total == 8
    assert result.improved == 8
    assert result.mean_cer_rel_change <= -0.30
    assert result.passed is True
    assert result.line().startswith("GATE PASS improved=8/8")


def test_gate_boundary_six_of_eight_and_exactly_minus_thirty(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    improved = {lang: 0.48 for lang in LANGS[:6]}
    unchanged = {lang: 0.80 for lang in LANGS[6:]}
    set_cer(results, base=0.8, ft_by_lang={**improved, **unchanged})
    result = gate_report(results)
    assert result.improved == 6
    assert result.mean_cer_rel_change == pytest.approx(-0.30)
    assert result.passed is True
    assert result.line().startswith("GATE PASS improved=6/8")


def test_gate_fails_with_five_improved_languages(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    improved = {lang: 0.40 for lang in LANGS[:5]}
    unchanged = {lang: 0.80 for lang in LANGS[5:]}
    set_cer(results, base=0.8, ft_by_lang={**improved, **unchanged})
    result = gate_report(results)
    assert result.improved == 5
    assert result.passed is False
    assert result.line().startswith("GATE FAIL improved=5/8")


def test_gate_fails_at_minus_twenty_nine_percent(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    set_cer(results, base=1.0, ft_by_lang={lang: 0.71 for lang in LANGS})
    result = gate_report(results)
    assert result.improved == 8
    assert result.mean_cer_rel_change == pytest.approx(-0.29)
    assert result.passed is False


def test_gate_passes_at_minus_thirty_one_percent(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    set_cer(results, base=1.0, ft_by_lang={lang: 0.69 for lang in LANGS})
    result = gate_report(results)
    assert result.passed is True


def test_report_cli_check_pass_and_fail(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    runner = CliRunner()

    result = runner.invoke(eval_app, ["report", "--results", str(results)])
    assert result.exit_code == 0
    assert (results / "REPORT.md").is_file()

    result = runner.invoke(eval_app, ["report", "--check", "--results", str(results)])
    assert result.exit_code == 0
    assert "REPORT UP TO DATE" in result.output

    summary = results / "eval" / "pa.json"
    payload = json.loads(summary.read_text(encoding="utf-8"))
    payload["systems"]["ft"]["cer"] = 0.5
    summary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    result = runner.invoke(eval_app, ["report", "--check", "--results", str(results)])
    assert result.exit_code == 1
    assert "REPORT STALE" in result.output


def test_report_cli_gate_pass_and_fail(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(eval_app, ["report", "--gate", "--results", str(FIXTURE_RESULTS)])
    assert result.exit_code == 0
    assert "GATE PASS improved=8/8" in result.output

    results = copy_fixture_results(tmp_path)
    set_cer(results, base=1.0, ft_by_lang={lang: 1.1 for lang in LANGS})
    result = runner.invoke(eval_app, ["report", "--gate", "--results", str(results)])
    assert result.exit_code == 1
    assert "GATE FAIL improved=0/8" in result.output
    assert "mean_cer_rel_change=+10.0%" in result.output


def test_root_report_delegation_uses_the_default_results_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from polyglot_tts.cli import app as root_app

    fixtures = FIXTURE_RESULTS.resolve()
    monkeypatch.chdir(tmp_path)
    shutil.copytree(fixtures, tmp_path / "results")
    runner = CliRunner()

    result = runner.invoke(root_app, ["report"])
    assert result.exit_code == 0
    assert (tmp_path / "results" / "REPORT.md").is_file()

    result = runner.invoke(root_app, ["report", "--check"])
    assert result.exit_code == 0
    assert "REPORT UP TO DATE" in result.output

    result = runner.invoke(root_app, ["report", "--gate"])
    assert result.exit_code == 0
    assert "GATE PASS improved=8/8" in result.output


def test_mos_rows_render_when_present(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    mos_dir = results / "mos"
    mos_dir.mkdir()
    payload = {
        "lang": "pa",
        "n_raters": 4,
        "excluded": 1,
        "systems": {
            "gt": {"mos": 4.10, "ci95": [3.9, 4.3]},
            "base": {"mos": 2.30, "ci95": [2.0, 2.6]},
            "ft": {"mos": 3.55, "ci95": [3.2, 3.9]},
        },
    }
    (mos_dir / "pa.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")

    report = render_report(results)
    assert "## MOS" in report
    assert (
        "| pa | 4 | 1 | 4.10 (3.90\u20134.30) | 2.30 (2.00\u20132.60) | 3.55 (3.20\u20133.90) |"
        in report
    )
    assert "## MOS" not in render_report(FIXTURE_RESULTS)


def test_bench_gpu_cores_render_when_recorded(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    bench = results / "bench" / "apple-m5.json"
    payload = json.loads(bench.read_text(encoding="utf-8"))
    payload["gpu_cores"] = 10
    bench.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    report = render_report(results)
    assert "10 GPU cores" in report
    assert "10 GPU cores" not in render_report(FIXTURE_RESULTS)


def write_readme(tmp_path: Path, block: str = "results pending") -> Path:
    readme = tmp_path / "README.md"
    readme.write_text(
        "# Project\n\nIntro paragraph.\n\n"
        f"<!-- results:start -->\n{block}\n<!-- results:end -->\n\n"
        "Footer paragraph.\n",
        encoding="utf-8",
    )
    return readme


def test_readme_block_renders_compact_table_and_gate_line(tmp_path: Path) -> None:
    from polyglot_tts.eval.report import render_readme_block

    results = copy_fixture_results(tmp_path)
    block = render_readme_block(results)
    lines = block.splitlines()
    assert lines[0].startswith("Averaged over the 8 languages, a speech recogniser makes 83 ")
    assert lines[1] == ""
    assert lines[2] == (
        "| Language | GT CER | Base CER | FT CER (95% CI) | Rel. change | "
        "SIM-WavLM | SIM-ECAPA | UTMOS |"
    )
    assert lines[3] == "|---|---|---|---|---|---|---|---|"
    assert (
        "| pa | 0.100 | 0.900 | 0.160 (0.136\u20130.184) | -82.2% | "
        "0.600 \u2192 0.760 | 0.280 \u2192 0.400 | 2.00 \u2192 2.90 |" in lines
    )
    assert any(line.startswith("| **Average (8)** |") for line in lines)
    assert lines[-1] == "GATE PASS improved=8/8 mean_cer_rel_change=-74.4%"


def test_update_readme_replaces_only_the_marked_block(tmp_path: Path) -> None:
    from polyglot_tts.eval.report import check_readme, update_readme

    results = copy_fixture_results(tmp_path)
    readme = write_readme(tmp_path)
    update_readme(results, readme)

    text = readme.read_text(encoding="utf-8")
    assert text.startswith("# Project\n\nIntro paragraph.\n\n<!-- results:start -->\n")
    assert text.endswith("<!-- results:end -->\n\nFooter paragraph.\n")
    assert "results pending" not in text
    assert "GATE PASS improved=8/8" in text
    assert check_readme(results, readme) is True
    first = text
    update_readme(results, readme)
    assert readme.read_text(encoding="utf-8") == first


def test_check_readme_reports_stale_and_missing_markers(tmp_path: Path) -> None:
    from polyglot_tts.eval.report import (
        README_END,
        README_START,
        check_readme,
        render_readme_block,
        update_readme,
    )

    results = copy_fixture_results(tmp_path)
    readme = write_readme(tmp_path)
    update_readme(results, readme)
    assert check_readme(results, readme) is True

    readme.write_text(
        readme.read_text(encoding="utf-8").replace("0.160", "0.999"),
        encoding="utf-8",
    )
    assert check_readme(results, readme) is False

    block = render_readme_block(results)
    for broken in (
        f"# Project\n{block}",
        f"# Project\n{README_START}\n{block}",
        f"# Project\n{README_END}\n{block}\n{README_START}\n",
    ):
        readme.write_text(broken, encoding="utf-8")
        with pytest.raises(ValueError, match="results:start"):
            check_readme(results, readme)
        with pytest.raises(ValueError, match="results:start"):
            update_readme(results, readme)


def test_report_cli_readme_update_and_check(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    readme = write_readme(tmp_path)
    runner = CliRunner()

    result = runner.invoke(
        eval_app,
        ["report", "--readme", str(readme), "--results", str(results)],
    )
    assert result.exit_code == 0, result.output
    assert "GATE PASS improved=8/8" in readme.read_text(encoding="utf-8")
    assert (results / "REPORT.md").is_file()

    result = runner.invoke(
        eval_app,
        ["report", "--check", "--readme", str(readme), "--results", str(results)],
    )
    assert result.exit_code == 0, result.output
    assert "README UP TO DATE" in result.output

    readme.write_text(
        readme.read_text(encoding="utf-8").replace("GATE PASS", "GATE FAIL"),
        encoding="utf-8",
    )
    result = runner.invoke(
        eval_app,
        ["report", "--check", "--readme", str(readme), "--results", str(results)],
    )
    assert result.exit_code == 1
    assert "README STALE" in result.output

    readme.write_text("# Project\n\nno markers here\n", encoding="utf-8")
    result = runner.invoke(
        eval_app,
        ["report", "--readme", str(readme), "--results", str(results)],
    )
    assert result.exit_code == 1
    assert "results:start" in result.output


def test_report_and_readme_show_seed_mean_and_std_when_present(tmp_path: Path) -> None:
    from polyglot_tts.eval.report import render_readme_block

    results = copy_fixture_results(tmp_path)
    for lang in LANGS:
        patch_summary(
            results,
            lang,
            {
                "base": {"cer_seed_mean": 0.900, "cer_seed_std": 0.020},
                "ft": {"cer_seed_mean": 0.160, "cer_seed_std": 0.012},
            },
        )
    report = render_report(results)
    pa_row = next(line for line in report.splitlines() if line.startswith("| pa |"))
    assert "0.900 \u00b1 0.020" in pa_row
    assert "0.160 \u00b1 0.012" in pa_row
    assert "0.160 \u00b1 0.012" not in render_report(FIXTURE_RESULTS)

    block = render_readme_block(results)
    pa_block = next(line for line in block.splitlines() if line.startswith("| pa |"))
    assert "0.900 \u00b1 0.020" in pa_block
    assert "0.160 \u00b1 0.012 (0.136\u20130.184)" in pa_block
    assert "\u00b1" not in render_readme_block(FIXTURE_RESULTS)
