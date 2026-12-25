"""README check default and per-system averages in the report."""

from __future__ import annotations

import json
import shutil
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


def _set_rates(results: Path, rates: dict[str, tuple[float, float, float]]) -> None:
    """Keep only these languages, with (recordings, base, fine-tuned) error rates."""
    for path in (results / "eval").glob("*.json"):
        if path.stem not in rates:
            path.unlink()
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        for system, rate in zip(("gt", "base", "ft"), rates[path.stem], strict=True):
            payload["systems"][system]["cer"] = rate
            payload["systems"][system].pop("cer_seed_mean", None)
        path.write_text(json.dumps(payload), encoding="utf-8")


def test_readme_says_the_average_in_plain_words_above_the_table(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    _set_rates(results, {"pa": (0.10, 1.30, 0.204), "ta": (0.05, 0.90, 0.20)})
    lines = render_readme_block(results).splitlines()
    assert lines[0] == (
        "Averaged over the 2 languages, a speech recogniser makes 110 mistakes per 100 "
        "characters with the base model and 20 with the adapters (8 on recordings of people)."
    )
    assert lines[1] == ""
    assert lines[2].startswith("| Language |")
    average = next(line for line in lines if line.startswith("| **Average (2)** |"))
    assert "| 0.075 | 1.100 | 0.202 |" in average


def test_readme_sentence_for_one_language(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    _set_rates(results, {"pa": (0.10, 0.50, 0.20)})
    assert render_readme_block(results).startswith(
        "In the one language measured, a speech recogniser makes 50 mistakes per 100 "
    )


RATES = {"pa": (0.10, 1.30, 0.20), "ta": (0.05, 0.90, 0.20)}


def _add_short_limit(results: Path, rates: dict[str, tuple[float, float, float]]) -> Path:
    """Give the results the full limit, and the same clips scored with the old one."""
    short = results / "transcript-limit-224"
    shutil.copytree(results / "eval", short)
    for path in (results / "eval").glob("*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["asr"]["max_tokens"] = 445
        path.write_text(json.dumps(payload), encoding="utf-8")
        old = json.loads((short / path.name).read_text(encoding="utf-8"))
        for system, rate in zip(("gt", "base", "ft"), rates[path.stem], strict=True):
            old["systems"][system]["cer"] = rate
        (short / path.name).write_text(json.dumps(old), encoding="utf-8")
    return short


def test_both_transcript_limits_stand_side_by_side(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    _set_rates(results, RATES)
    assert "224" not in render_readme_block(results)
    _add_short_limit(results, {"pa": (0.20, 0.80, 0.40), "ta": (0.10, 0.80, 0.20)})
    block = render_readme_block(results)
    assert (
        "The recogniser first stopped after 224 tokens, too early for long sentences. "
        "Scored that way, the same clips give 80 with the base model and 30 with the adapters "
        "(15 for people): 62.5% fewer mistakes with the adapters instead of 81.8%."
    ) in block.splitlines()[0]
    for page in (block, render_report(results)):
        lines = page.splitlines()
        header = next(line for line in lines if line.startswith("| Language |"))
        assert "| At 224 tokens |" in header
        rule = lines[lines.index(header) + 1]
        assert rule.count("|") == header.count("|")
        rows = {lang: next(x for x in lines if x.startswith(f"| {lang} |")) for lang in RATES}
        assert "| -84.6% | -50.0% |" in rows["pa"]
        assert "| -77.8% | -75.0% |" in rows["ta"]
        average = next(line for line in lines if line.startswith("| **Average (2)** |"))
        assert "| -81.8% | -62.5% |" in average
        assert average.count("|") == header.count("|")


def test_the_old_limit_needs_the_same_languages(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    _set_rates(results, RATES)
    (_add_short_limit(results, RATES) / "ta.json").unlink()
    with pytest.raises(ValueError, match=r"transcript-limit-224.*ta"):
        render_readme_block(results)


@pytest.mark.parametrize(
    ("field", "value", "named"),
    [("repetition_stop", 7, "stop rule"), ("voice_id", "another", "voice")],
)
def test_the_old_limit_needs_the_same_clips(
    tmp_path: Path, field: str, value: object, named: str
) -> None:
    results = copy_fixture_results(tmp_path)
    _set_rates(results, RATES)
    path = _add_short_limit(results, RATES) / "pa.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload[field] = value
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=named):
        render_readme_block(results)


def test_scores_with_the_full_limit_are_not_the_old_ones(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    _set_rates(results, RATES)
    short = _add_short_limit(results, RATES)
    shutil.copy(results / "eval" / "pa.json", short / "pa.json")
    with pytest.raises(ValueError, match=r"pa.*445"):
        render_readme_block(results)


def test_one_table_has_one_transcript_limit(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    path = results / "eval" / "pa.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["asr"]["max_tokens"] = 445
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="recogniser"):
        render_report(results)
