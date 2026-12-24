"""End-to-end tests for `ptl site render-audio`, `build` and `check`."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest
from typer.testing import CliRunner

from polyglot_tts.site import build as site_build
from polyglot_tts.site import check as site_check
from polyglot_tts.site import render as site_render
from polyglot_tts.site.cli import app as site_app
from polyglot_tts.site.sentences import BENCH_SOURCE, load_sentences
from tests.site.helpers import FIXTURE_RESULTS, write_all_eval_subsets

LANGS = ("pa", "ta", "bn", "ur", "fa", "uk", "vi", "ro")
runner = CliRunner()


@dataclass(frozen=True)
class BuiltSite:
    eval_dir: Path
    audio: Path
    dist: Path


@pytest.fixture(scope="module")
def built_site(tmp_path_factory: pytest.TempPathFactory) -> BuiltSite:
    base = tmp_path_factory.mktemp("site")
    eval_dir = base / "eval"
    write_all_eval_subsets(eval_dir, 5)
    audio = base / "audio"
    site_render.render_audio(
        engine="fake", results=FIXTURE_RESULTS, eval_dir=eval_dir, items=5, out=audio
    )
    dist = base / "dist"
    site_build.build_site(results=FIXTURE_RESULTS, audio=audio, out=dist)
    return BuiltSite(eval_dir=eval_dir, audio=audio, dist=dist)


def test_render_audio_writes_eighty_clips_and_the_manifest(
    built_site: BuiltSite,
) -> None:
    clips = sorted(built_site.audio.glob("*/[bf]*/*.mp3"))
    assert len(clips) == 80
    for lang in LANGS:
        for system in ("base", "ft"):
            files = sorted((built_site.audio / lang / system).glob("*.mp3"))
            assert len(files) == 5, (lang, system)
    manifest = load_sentences(built_site.audio / "sentences.json")
    assert [entry.lang for entry in manifest.languages] == list(LANGS)
    assert all(len(entry.sentences) == 5 for entry in manifest.languages)
    assert all(entry.source == "eval-subset" for entry in manifest.languages)
    assert all(
        sentence.english is not None for entry in manifest.languages for sentence in entry.sentences
    )


def test_build_copies_clips_and_renders_the_grid(built_site: BuiltSite) -> None:
    assert (built_site.dist / "index.html").is_file()
    assert (built_site.dist / "site.css").is_file()
    assert len(list(built_site.dist.glob("audio/*/[bf]*/*.mp3"))) == 80
    html = (built_site.dist / "index.html").read_text(encoding="utf-8")
    assert html.count('src="audio/') == 80
    assert '<link rel="stylesheet" href="site.css">' in html
    assert html.count("English gloss") >= 40
    for label in ("Base model", "Fine-tuned", "Benchmarks", "Concurrency"):
        assert label in html
    assert "Preset voices only" in html
    assert "CC-BY-4.0" in html
    assert "github.com" in html


def test_build_escapes_sentence_text(built_site: BuiltSite) -> None:
    html = (built_site.dist / "index.html").read_text(encoding="utf-8")
    assert "&amp;" in html
    assert "<b> characters" not in html


def test_check_accepts_the_built_site(built_site: BuiltSite) -> None:
    result = site_check.check_site(built_site.dist)
    assert result.ok, result.problems
    assert result.grid == "8x2x5"


def test_check_fails_on_a_missing_file(built_site: BuiltSite, tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    shutil.copytree(built_site.dist, dist)
    victim = next(dist.glob("audio/pa/base/*.mp3"))
    victim.unlink()
    result = site_check.check_site(dist)
    assert not result.ok
    assert any("missing file" in problem and victim.name in problem for problem in result.problems)


def test_check_fails_on_an_oversized_file(built_site: BuiltSite, tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    shutil.copytree(built_site.dist, dist)
    victim = next(dist.glob("audio/pa/ft/*.mp3"))
    with victim.open("ab") as handle:
        handle.write(b"\0" * (site_check.MAX_ASSET_BYTES + 1))
    result = site_check.check_site(dist)
    assert not result.ok
    assert any("oversized" in problem for problem in result.problems)


def test_check_fails_on_external_assets(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text(
        '<link rel="stylesheet" href="https://cdn.example.com/x.css">', encoding="utf-8"
    )
    result = site_check.check_site(dist)
    assert not result.ok
    assert any("external host" in problem for problem in result.problems)
    assert all("cdn.example.com/x.css" not in problem for problem in result.problems)


def test_check_reports_a_missing_index(tmp_path: Path) -> None:
    result = site_check.check_site(tmp_path / "nothing")
    assert not result.ok
    assert result.problems == ["index.html is missing"]


def test_check_cli_prints_site_ok(built_site: BuiltSite) -> None:
    result = runner.invoke(site_app, ["check", "--out", str(built_site.dist)])
    assert result.exit_code == 0
    assert "SITE OK 8x2x5" in result.output


def test_check_cli_prints_fail_and_exits_one(built_site: BuiltSite, tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    shutil.copytree(built_site.dist, dist)
    next(dist.glob("audio/ta/base/*.mp3")).unlink()
    result = runner.invoke(site_app, ["check", "--out", str(dist)])
    assert result.exit_code == 1
    assert "SITE FAIL" in result.output
    assert "missing file" in result.stderr


def test_cli_render_build_and_check_with_items_override(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval"
    write_all_eval_subsets(eval_dir, 3)
    audio = tmp_path / "audio"
    dist = tmp_path / "dist"
    rendered = runner.invoke(
        site_app,
        [
            "render-audio",
            "--engine",
            "fake",
            "--results",
            str(FIXTURE_RESULTS),
            "--eval-dir",
            str(eval_dir),
            "--items",
            "2",
            "--out",
            str(audio),
        ],
    )
    assert rendered.exit_code == 0, rendered.output
    assert "RENDER OK" in rendered.output
    assert len(list(audio.glob("*/[bf]*/*.mp3"))) == 32
    built = runner.invoke(
        site_app,
        [
            "build",
            "--results",
            str(FIXTURE_RESULTS),
            "--audio",
            str(audio),
            "--out",
            str(dist),
        ],
    )
    assert built.exit_code == 0, built.output
    assert "SITE BUILT 8x2x2" in built.output
    checked = runner.invoke(site_app, ["check", "--out", str(dist)])
    assert checked.exit_code == 0, checked.output
    assert "SITE OK 8x2x2" in checked.output


def test_render_restricts_clips_to_evaluated_utterances(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval"
    write_all_eval_subsets(eval_dir, 5)
    results = tmp_path / "results" / "eval"
    results.mkdir(parents=True)
    evaluated = ["fleurs_pa_0001", "fleurs_pa_0002"]
    rows = "".join(
        json.dumps({"utt_id": utt_id, "lang": "pa", "system": "ft"}) + "\n" for utt_id in evaluated
    )
    (results / "pa.utts.jsonl").write_text(rows, encoding="utf-8")
    audio = tmp_path / "audio"
    site_render.render_audio(
        engine="fake",
        results=tmp_path / "results",
        eval_dir=eval_dir,
        items=2,
        out=audio,
    )
    manifest = load_sentences(audio / "sentences.json")
    by_lang = {entry.lang: entry for entry in manifest.languages}
    assert [sentence.sentence_id for sentence in by_lang["pa"].sentences] == evaluated
    assert by_lang["ta"].source == "eval-subset"


def test_render_falls_back_to_bench_texts(tmp_path: Path) -> None:
    audio = tmp_path / "audio"
    report = site_render.render_audio(
        engine="fake",
        results=FIXTURE_RESULTS,
        eval_dir=tmp_path / "no-data",
        bench_path="bench/texts.jsonl",
        items=5,
        out=audio,
    )
    assert (report.languages, report.sentences_per_language, report.clips) == (
        list(LANGS),
        5,
        80,
    )
    manifest = load_sentences(audio / "sentences.json")
    assert all(entry.source == BENCH_SOURCE for entry in manifest.languages)


def test_render_rejects_an_unknown_engine(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown engine"):
        site_render.render_audio(engine="banana", out=tmp_path / "audio")


def test_build_with_results_but_no_audio_renders_an_empty_audio_banner(
    tmp_path: Path,
) -> None:
    dist = tmp_path / "dist"
    report = site_build.build_site(results=FIXTURE_RESULTS, audio=tmp_path / "missing", out=dist)
    assert report.empty is False
    assert report.empty_audio is True
    assert (report.languages, report.clips) == (0, 0)
    html = (dist / "index.html").read_text(encoding="utf-8")
    assert "Audio samples not rendered yet" in html
    assert "ptl site render-audio" in html
    assert "<audio" not in html
    assert 'name="ptl-no-audio"' in html
    checked = site_check.check_site(dist)
    assert checked.ok, checked.problems
    assert checked.grid == "0x0x0"
    (tmp_path / "missing").mkdir()
    result = runner.invoke(
        site_app,
        [
            "build",
            "--results",
            str(FIXTURE_RESULTS),
            "--audio",
            str(tmp_path / "missing"),
            "--out",
            str(dist),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "SITE BUILT 0x0x0" in result.output
    assert "audio not rendered yet" in result.output.lower()
    check = runner.invoke(site_app, ["check", "--out", str(dist)])
    assert check.exit_code == 0, check.output
    assert "SITE OK 0x0x0" in check.output


def test_build_requires_a_summary_for_every_language(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval"
    write_all_eval_subsets(eval_dir, 1)
    audio = tmp_path / "audio"
    site_render.render_audio(
        engine="fake", results=FIXTURE_RESULTS, eval_dir=eval_dir, items=1, out=audio
    )
    results = tmp_path / "results"
    shutil.copytree(FIXTURE_RESULTS, results)
    (results / "eval" / "ro.json").unlink()
    with pytest.raises(FileNotFoundError, match="ro"):
        site_build.build_site(results=results, audio=audio, out=tmp_path / "dist")


def test_build_without_results_renders_empty_state_page(tmp_path: Path) -> None:
    results = tmp_path / "results"
    audio = tmp_path / "audio"
    dist = tmp_path / "dist"
    report = site_build.build_site(results=results, audio=audio, out=dist)
    assert report.empty is True
    assert (report.languages, report.clips) == (0, 0)
    html = (dist / "index.html").read_text(encoding="utf-8")
    assert "No results yet" in html
    assert "<audio" not in html
    assert 'name="ptl-empty"' in html
    assert (dist / "site.css").is_file()
    result = site_check.check_site(dist)
    assert result.ok, result.problems
    assert result.grid == "0x0x0"


def test_cli_without_options_may_find_no_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shutil.copytree("configs", tmp_path / "configs")
    monkeypatch.chdir(tmp_path)
    built = runner.invoke(site_app, ["build"])
    assert built.exit_code == 0, built.output
    assert "no results yet" in built.output.lower()


def test_cli_builds_and_checks_the_empty_state_page(tmp_path: Path) -> None:
    results = tmp_path / "results"
    audio = tmp_path / "audio"
    dist = tmp_path / "dist"
    results.mkdir()
    audio.mkdir()
    built = runner.invoke(
        site_app,
        [
            "build",
            "--results",
            str(results),
            "--audio",
            str(audio),
            "--out",
            str(dist),
        ],
    )
    assert built.exit_code == 0, built.output
    assert "SITE BUILT 0x0x0" in built.output
    assert "no results yet" in built.output.lower()
    checked = runner.invoke(site_app, ["check", "--out", str(dist)])
    assert checked.exit_code == 0, checked.output
    assert "SITE OK 0x0x0" in checked.output
