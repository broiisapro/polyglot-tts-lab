"""The page's summary sections: scores, remaining mistakes, speed, method.

Every number comes from made-up results of the real shape. The mistakes page is
written by the same code `ptl eval errors` uses, so a change to its format
fails here.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from polyglot_tts.eval.breakdown import break_down, load_language, render_breakdown
from polyglot_tts.eval.report import load_summaries
from polyglot_tts.site import build as site_build
from polyglot_tts.site import check as site_check
from polyglot_tts.site.cli import app as site_app
from tests.site.helpers import FIXTURE_RESULTS

SENTENCES = 12
REFERENCE = "abcdefghij abcdefghi"  # 20 characters
# Characters dropped from the end of every sentence, so the rate is that / 20.
DROPPED = {"gt": 1, "base": 16, "ft": 4}


def made_up_results(root: Path, langs: tuple[str, ...] = ("pa", "ta")) -> Path:
    """Summaries and per-sentence rows that agree with each other."""
    results = root / "results"
    items = root / "items"
    (results / "eval").mkdir(parents=True)
    items.mkdir()
    for lang in langs:
        summary = json.loads((FIXTURE_RESULTS / "eval" / f"{lang}.json").read_text("utf-8"))
        summary["n_utts"] = SENTENCES
        for system, dropped in DROPPED.items():
            summary["systems"][system]["cer"] = dropped / len(REFERENCE)
        (results / "eval" / f"{lang}.json").write_text(json.dumps(summary), encoding="utf-8")
        sentences, rows = [], []
        for number in range(SENTENCES):
            utt_id = f"{lang}_{number}"
            sentences.append(
                {
                    "utt_id": utt_id,
                    "lang": lang,
                    "fleurs_id": number,
                    "text": REFERENCE,
                    "text_norm": REFERENCE,
                    "gt_audio_path": "",
                }
            )
            rows += [
                {
                    "utt_id": utt_id,
                    "system": system,
                    "cer": dropped / len(REFERENCE),
                    "hypothesis_norm": REFERENCE[:-dropped],
                    "duration_s": 2.0,
                }
                for system, dropped in DROPPED.items()
            ]
        _write_lines(items / f"{lang}.jsonl", sentences)
        _write_lines(results / "eval" / f"{lang}.utts.jsonl", rows)
    return results


def _write_lines(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def write_breakdown(results: Path, langs: tuple[str, ...] = ("pa", "ta")) -> Path:
    items = results.parent / "items"
    page = render_breakdown(
        [break_down(load_language(lang, results / "eval", items)) for lang in langs]
    )
    path = results / "error-breakdown.md"
    path.write_text(page, encoding="utf-8")
    return path


def build(root: Path, results: Path) -> str:
    dist = root / "dist"
    site_build.build_site(results=results, audio=root / "no-audio", out=dist, mos=root / "no-mos")
    checked = site_check.check_site(dist)
    assert checked.ok, checked.problems
    return (dist / "index.html").read_text(encoding="utf-8")


def section(html: str, name: str) -> str:
    """The visible words of one section."""
    found = re.search(rf'<section\b[^>]*id="{name}"[^>]*>(.*?)</section>', html, re.DOTALL)
    assert found, f"no {name} section"
    return " ".join(re.sub(r"<[^>]+>", " ", found.group(1)).split())


def table_rows(html: str, name: str) -> list[list[str]]:
    found = re.search(rf'<section\b[^>]*id="{name}"[^>]*>(.*?)</section>', html, re.DOTALL)
    assert found, f"no {name} section"
    return [
        [" ".join(re.sub(r"<[^>]+>", " ", cell).split()) for cell in cells]
        for row in re.findall(r"<tr>(.*?)</tr>", found.group(1), re.DOTALL)
        if (cells := re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", row, re.DOTALL))
    ]


def test_the_scores_are_on_the_page_before_any_audio_exists(tmp_path: Path) -> None:
    html = build(tmp_path, made_up_results(tmp_path))
    rows = table_rows(html, "overview")
    # Language, before, after, real recordings, change: per 100 characters.
    assert rows[1] == ["Punjabi", "80.0", "20.0", "5.0", "75.0% fewer"]
    assert rows[2][0] == "Tamil"
    assert rows[-1] == ["Average", "80.0", "20.0", "5.0", "75.0% fewer"]
    words = section(html, "overview")
    assert "mistakes per 100 characters" in words
    assert "fell from 80.0 to 20.0" in words


def test_a_score_that_got_worse_is_said_to_be_worse(tmp_path: Path) -> None:
    results = made_up_results(tmp_path, ("pa",))
    path = results / "eval" / "pa.json"
    summary = json.loads(path.read_text("utf-8"))
    summary["systems"]["ft"]["cer"] = 1.0
    path.write_text(json.dumps(summary), encoding="utf-8")
    html = build(tmp_path, results)
    assert table_rows(html, "overview")[1][-1] == "25.0% more"
    assert "rose from 80.0 to 100.0" in section(html, "overview")


def test_repeated_runs_show_their_average(tmp_path: Path) -> None:
    results = made_up_results(tmp_path, ("pa",))
    path = results / "eval" / "pa.json"
    summary = json.loads(path.read_text("utf-8"))
    summary["systems"]["ft"] |= {"cer_seed_mean": 0.3, "cer_seed_std": 0.01}
    path.write_text(json.dumps(summary), encoding="utf-8")
    html = build(tmp_path, results)
    assert table_rows(html, "overview")[1][2] == "30.0"
    assert "average" in section(html, "method")


def test_the_method_is_told_in_everyday_words(tmp_path: Path) -> None:
    words = section(build(tmp_path, made_up_results(tmp_path)), "method")
    assert f"{SENTENCES} test sentences" in words
    assert "speech recogniser" in words
    assert "3 hours" in words
    assert "not people's opinions" in words


def test_the_remaining_mistakes_come_from_the_saved_breakdown(tmp_path: Path) -> None:
    results = made_up_results(tmp_path)
    write_breakdown(results)
    rows = table_rows(build(tmp_path, results), "errors")
    # Language, wrong, missing, extra, numbers heard, clips cut short.
    assert rows[1] == ["Punjabi", "0.0", "20.0", "0.0", "no numbers", "0 of 12"]
    assert len(rows) == 3


def test_without_a_breakdown_there_is_no_section_about_mistakes(tmp_path: Path) -> None:
    html = build(tmp_path, made_up_results(tmp_path))
    assert 'id="errors"' not in html
    assert 'href="#errors"' not in html


def test_a_breakdown_of_other_results_is_left_out_and_said_so(tmp_path: Path) -> None:
    results = made_up_results(tmp_path)
    write_breakdown(results)
    path = results / "eval" / "pa.json"
    summary = json.loads(path.read_text("utf-8"))
    summary["systems"]["ft"]["cer"] = 0.33
    path.write_text(json.dumps(summary), encoding="utf-8")
    assert 'id="errors"' not in build(tmp_path, results)
    built = CliRunner().invoke(
        site_app, ["build", "--results", str(results), "--out", str(tmp_path / "again")]
    )
    assert built.exit_code == 0, built.output
    assert "error-breakdown.md was made from other results" in built.output


def test_a_breakdown_that_cannot_be_read_is_named(tmp_path: Path) -> None:
    results = made_up_results(tmp_path)
    (results / "error-breakdown.md").write_text("# something else\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"error-breakdown\.md"):
        build(tmp_path, results)


def test_speed_is_said_in_words(tmp_path: Path) -> None:
    results = made_up_results(tmp_path)
    shutil.copytree(FIXTURE_RESULTS / "bench", results / "bench")
    words = section(build(tmp_path, results), "benchmarks")
    assert "first sound comes after 0.62 seconds" in words
    assert "0.74 seconds to make one second of speech" in words
    assert "faster than real time" in words
    assert "Apple M5" in words


def test_without_a_speed_report_there_is_no_speed_section(tmp_path: Path) -> None:
    html = build(tmp_path, made_up_results(tmp_path))
    assert 'id="benchmarks"' not in html
    assert "No benchmark report" not in html


def test_the_page_lists_the_sections_it_has(tmp_path: Path) -> None:
    results = made_up_results(tmp_path)
    write_breakdown(results)
    html = build(tmp_path, results)
    contents = re.search(r'aria-label="On this page">(.*?)</nav>', html, re.DOTALL)
    assert contents
    assert re.findall(r'href="#([a-z]+)"', contents.group(1)) == ["overview", "errors", "method"]


def test_no_results_means_no_summary_sections(tmp_path: Path) -> None:
    (tmp_path / "results").mkdir()
    html = build(tmp_path, tmp_path / "results")
    for name in ("overview", "errors", "method", "benchmarks"):
        assert f'id="{name}"' not in html


def set_training_source(results: Path, lang: str, source: str) -> None:
    path = results / "eval" / f"{lang}.json"
    summary = json.loads(path.read_text("utf-8"))
    summary["adapter"]["train_source"] = source
    path.write_text(json.dumps(summary), encoding="utf-8")


def test_it_says_which_languages_trained_on_the_collection_they_are_tested_on(
    tmp_path: Path,
) -> None:
    results = made_up_results(tmp_path, ("pa", "ta", "uk"))
    for lang, source in (("pa", "fleurs-train"), ("ta", "fleurs-train"), ("uk", "cv-scs-27.0")):
        set_training_source(results, lang, source)
    words = section(build(tmp_path, results), "method")
    assert "Punjabi and Tamil were trained on recordings from FLEURS" in words
    assert "the same collection the test sentences come from" in words
    assert "Ukrainian was trained on recordings from elsewhere" in words


def test_nothing_is_said_about_a_shared_collection_when_there_is_none(tmp_path: Path) -> None:
    results = made_up_results(tmp_path, ("uk",))
    set_training_source(results, "uk", "cv-scs-27.0")
    words = section(build(tmp_path, results), "method")
    assert "same collection" not in words


def allow_longer_transcripts(
    results: Path, langs: tuple[str, ...], shorter: tuple[str, ...]
) -> None:
    """Scores made with the longer limit, with the shorter one's kept beside them.

    With the shorter limit the base model made 60 mistakes per 100 characters and
    not 80, so the gain to 20 was 66.7% and not 75%.
    """
    kept = results / "transcript-limit-224"
    kept.mkdir()
    for lang in langs:
        path = results / "eval" / f"{lang}.json"
        summary = json.loads(path.read_text("utf-8"))
        if lang in shorter:
            old = json.loads(path.read_text("utf-8"))
            old["systems"]["base"]["cer"] = 0.6
            (kept / f"{lang}.json").write_text(json.dumps(old), encoding="utf-8")
        summary["asr"]["max_tokens"] = 448
        path.write_text(json.dumps(summary), encoding="utf-8")


def test_a_gain_is_given_for_both_transcript_limits(tmp_path: Path) -> None:
    results = made_up_results(tmp_path)
    allow_longer_transcripts(results, ("pa", "ta"), ("pa", "ta"))
    html = build(tmp_path, results)
    both = "75.0% fewer or 66.7% fewer"
    assert [row[-1] for row in table_rows(html, "overview")[1:]] == [both, both, both]
    words = section(html, "overview")
    assert "fell from 80.0 to 20.0" in words
    assert "Counted the more cautious way, it is from 60.0 to 20.0" in words
    assert "babble" in words
    assert "no second figure" not in words


def test_languages_without_a_shorter_score_are_named(tmp_path: Path) -> None:
    results = made_up_results(tmp_path)
    allow_longer_transcripts(results, ("pa", "ta"), ("pa",))
    html = build(tmp_path, results)
    rows = table_rows(html, "overview")
    assert rows[2][-1] == "75.0% fewer"
    words = section(html, "overview")
    assert "no second figure for Tamil" in words
    # The cautious average takes the smaller gain where there are two.
    assert "Counted the more cautious way, it is from 70.0 to 20.0" in words


@pytest.mark.parametrize("change", ["same limit", "other stop rule"])
def test_scores_that_cannot_be_compared_are_not_set_beside_each_other(
    tmp_path: Path, change: str
) -> None:
    results = made_up_results(tmp_path, ("pa",))
    allow_longer_transcripts(results, ("pa",), ("pa",))
    path = results / "transcript-limit-224" / "pa.json"
    old = json.loads(path.read_text("utf-8"))
    if change == "same limit":
        old["asr"]["max_tokens"] = 448
    else:
        old["repetition_stop"] = 5
    path.write_text(json.dumps(old), encoding="utf-8")
    assert "shorter limit" not in build(tmp_path, results)
    assert "or 66.7%" not in build(tmp_path, results)


def test_the_table_beside_the_clips_gives_both_gains_too(tmp_path: Path) -> None:
    results = made_up_results(tmp_path, ("pa",))
    summaries = load_summaries(results)
    cell = site_build.format_metric_row("pa", summaries, (0.6, 0.2)).cer_change
    assert cell == "-75.0% (-66.7% with the shorter limit)"
    assert site_build.format_metric_row("pa", summaries).cer_change == "-75.0%"
