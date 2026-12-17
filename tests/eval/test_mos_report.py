"""MOS rows in REPORT.md and the README block, and MOS pending wording (E11)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from polyglot_tts.eval.report import (
    check_readme,
    check_report,
    render_readme_block,
    render_report,
    update_readme,
    write_report,
)
from polyglot_tts.mos.aggregate import aggregate_kit

FIXTURE_RESULTS = Path("tests/fixtures/results")
FIXTURE_MOS = Path("tests/fixtures/mos")


def copy_fixture_results(tmp_path: Path) -> Path:
    target = tmp_path / "results"
    shutil.copytree(FIXTURE_RESULTS, target)
    return target


def write_mos(results: Path, lang: str, payload: dict[str, object]) -> None:
    directory = results / "mos"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{lang}.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")


def mos_payload(
    lang: str, *, offset: float = 0.0, raters: int = 4, excluded: int = 1
) -> dict[str, object]:
    return {
        "lang": lang,
        "n_raters": raters,
        "excluded": excluded,
        "systems": {
            "gt": {"mos": 4.10 + offset, "ci95": [3.9 + offset, 4.3 + offset]},
            "base": {"mos": 2.30 + offset, "ci95": [2.0 + offset, 2.6 + offset]},
            "ft": {"mos": 3.55 + offset, "ci95": [3.2 + offset, 3.9 + offset]},
        },
    }


def write_readme(tmp_path: Path) -> Path:
    readme = tmp_path / "README.md"
    readme.write_text(
        "# Project\n\nIntro.\n\n<!-- results:start -->\nresults pending\n<!-- results:end -->\n",
        encoding="utf-8",
    )
    return readme


def test_report_and_readme_say_mos_pending_without_mos_results(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    report = render_report(results)
    assert "MOS pending" in report
    assert "## MOS" not in report

    block = render_readme_block(results)
    assert "MOS pending" in block
    assert block.splitlines()[-1].startswith("GATE PASS improved=8/8")

    readme = write_readme(tmp_path)
    update_readme(results, readme)
    assert check_readme(results, readme) is True
    assert "MOS pending" in readme.read_text(encoding="utf-8")

    write_report(results)
    assert check_report(results) is True
    assert "MOS pending" in (results / "REPORT.md").read_text(encoding="utf-8")


def test_report_and_readme_include_mos_rows_with_cis_and_rater_counts(
    tmp_path: Path,
) -> None:
    results = copy_fixture_results(tmp_path)
    write_mos(results, "pa", mos_payload("pa"))
    write_mos(results, "ur", mos_payload("ur", offset=0.10, raters=3, excluded=2))

    report = render_report(results)
    assert "## MOS" in report
    assert "| Language | Raters | Excluded | GT MOS | Base MOS | FT MOS |" in report
    assert (
        "| pa | 4 | 1 | 4.10 (3.90\u20134.30) | 2.30 (2.00\u20132.60) | 3.55 (3.20\u20133.90) |"
        in report
    )
    assert "| ur | 3 | 2 | 4.20 (4.00\u20134.40)" in report
    assert "MOS pending for: ta." in report
    assert "MOS pending (no" not in report

    block = render_readme_block(results)
    assert "| Language | Raters | Excluded | GT MOS | Base MOS | FT MOS |" in block
    assert (
        "| pa | 4 | 1 | 4.10 (3.90\u20134.30) | 2.30 (2.00\u20132.60) | 3.55 (3.20\u20133.90) |"
        in block
    )
    assert "| ur | 3 | 2 | 4.20 (4.00\u20134.40)" in block
    assert "MOS pending for: ta." in block
    assert block.splitlines()[-1].startswith("GATE PASS improved=8/8")

    readme = write_readme(tmp_path)
    update_readme(results, readme)
    assert check_readme(results, readme) is True
    write_report(results)
    assert check_report(results) is True

    # A stale MOS result invalidates both REPORT.md and the README block.
    path = results / "mos" / "pa.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["systems"]["ft"]["mos"] = 4.90
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    assert check_report(results) is False
    assert check_readme(results, readme) is False


def test_mos_aggregate_output_renders_without_schema_changes(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    aggregated = aggregate_kit(
        kit_id="fixture",
        ratings_dir=FIXTURE_MOS,
        kits_dir=FIXTURE_MOS / "kit",
        out=results / "mos",
    )
    assert aggregated.lang == "pa"
    assert aggregated.kept == 4
    assert aggregated.excluded == 1
    assert aggregated.output == results / "mos" / "pa.json"

    report = render_report(results)
    assert "## MOS" in report
    assert "| pa | 4 | 1 |" in report
    block = render_readme_block(results)
    assert "| pa | 4 | 1 |" in block
    assert "MOS pending for: ta, ur." in report
    assert "MOS pending for: ta, ur." in block
    write_report(results)
    assert check_report(results) is True
