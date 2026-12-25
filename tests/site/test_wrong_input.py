"""What the site commands do with input that is wrong."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from polyglot_tts.site import render as site_render
from polyglot_tts.site.cli import app as site_app
from polyglot_tts.site.sentences import load_eval_subset, load_sentences
from tests.site.helpers import FIXTURE_RESULTS, write_all_eval_subsets

runner = CliRunner()


@pytest.mark.parametrize("option", ["--results", "--audio", "--mos"])
@pytest.mark.parametrize("as_file", [False, True])
def test_build_stops_at_a_named_folder_that_is_not_there(
    tmp_path: Path, option: str, as_file: bool
) -> None:
    named = tmp_path / "nope"
    if as_file:
        named.write_text("x", encoding="utf-8")
    out = tmp_path / "dist"
    built = runner.invoke(site_app, ["build", option, str(named), "--out", str(out)])
    assert built.exit_code == 1, built.output
    assert f"{option}: no folder at {named}" in built.output
    assert not out.exists(), "nothing may be published from a typo"


@pytest.mark.parametrize("option", ["--results", "--eval-dir"])
def test_render_stops_at_a_named_folder_that_is_not_there(tmp_path: Path, option: str) -> None:
    out = tmp_path / "audio"
    rendered = runner.invoke(
        site_app,
        ["render-audio", "--engine", "fake", option, str(tmp_path / "nope"), "--out", str(out)],
    )
    assert rendered.exit_code == 1, rendered.output
    assert "no folder at" in rendered.output
    assert not out.exists()


def test_render_makes_no_clip_when_a_later_language_is_broken(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval"
    write_all_eval_subsets(eval_dir, 2)
    (eval_dir / "ro.jsonl").write_text("not json\n", encoding="utf-8")
    out = tmp_path / "audio"
    with pytest.raises(ValueError, match=r"ro\.jsonl, line 1"):
        site_render.render_audio(
            engine="fake", results=FIXTURE_RESULTS, eval_dir=eval_dir, items=2, out=out
        )
    assert not out.exists()


def test_render_stops_before_speaking_when_it_cannot_write(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval"
    write_all_eval_subsets(eval_dir, 1)
    out = tmp_path / "file"
    out.write_text("x", encoding="utf-8")
    spoken: list[str] = []
    with pytest.raises(OSError, match="Not a directory"):
        site_render.render_audio(
            engine="fake",
            results=FIXTURE_RESULTS,
            eval_dir=eval_dir,
            items=1,
            out=out / "audio",
            progress=spoken.append,
        )
    assert spoken == []


def test_a_broken_sentence_file_is_named(tmp_path: Path) -> None:
    path = tmp_path / "pa.jsonl"
    path.write_text('\n{"utt_id": 1}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"pa\.jsonl, line 2"):
        load_eval_subset(path)


def test_a_broken_utterance_list_is_named(tmp_path: Path) -> None:
    path = tmp_path / "eval" / "pa.utts.jsonl"
    path.parent.mkdir()
    path.write_text(json.dumps({"utt_id": "a"}) + "\n{oops\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"pa\.utts\.jsonl, line 2"):
        site_render.evaluated_ids(tmp_path, "pa")


def test_a_broken_sentence_manifest_is_named(tmp_path: Path) -> None:
    path = tmp_path / "sentences.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match=r"sentences\.json"):
        load_sentences(path)


def test_building_from_copied_results_still_works(tmp_path: Path) -> None:
    results = tmp_path / "results"
    shutil.copytree(FIXTURE_RESULTS, results)
    (tmp_path / "audio").mkdir()
    built = runner.invoke(
        site_app,
        [
            "build",
            "--results",
            str(results),
            "--audio",
            str(tmp_path / "audio"),
            "--out",
            str(tmp_path / "dist"),
        ],
    )
    assert built.exit_code == 0, built.output


def test_a_line_separator_inside_a_sentence_does_not_split_it(tmp_path: Path) -> None:
    item = {
        "utt_id": "a",
        "lang": "pa",
        "fleurs_id": 1,
        "text": "one\u2028two\u0085three",
        "text_norm": "one two three",
        "gt_audio_path": "",
    }
    path = tmp_path / "pa.jsonl"
    path.write_text(json.dumps(item, ensure_ascii=False) + "\n", encoding="utf-8")
    assert [loaded.text for loaded in load_eval_subset(path)] == ["one\u2028two\u0085three"]
