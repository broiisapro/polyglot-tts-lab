"""`ptl mos kit` checks everything it was given before it makes any speech."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from polyglot_tts.mos.cli import app as mos_app
from tests.site.helpers import write_eval_subset

runner = CliRunner()


def build(tmp_path: Path, *extra: str, langs: str = "pa,ta", engine: str = "fake") -> Result:
    return runner.invoke(
        mos_app,
        [
            "kit",
            "--langs",
            langs,
            "--items",
            "2",
            "--engine",
            engine,
            "--eval-dir",
            str(tmp_path / "eval"),
            "--out",
            str(tmp_path / "kits"),
            "--site-out",
            str(tmp_path / "pages"),
            *extra,
        ],
    )


def nothing_was_made(tmp_path: Path) -> bool:
    return not any((tmp_path / name).is_dir() for name in ("kits", "pages"))


def test_a_missing_second_language_leaves_no_kit_at_all(tmp_path: Path) -> None:
    write_eval_subset(tmp_path / "eval", "pa", 2)
    result = build(tmp_path)
    assert result.exit_code == 1, result.output
    assert "ta" in result.output
    assert nothing_was_made(tmp_path)


def test_a_broken_second_language_is_named_and_leaves_nothing(tmp_path: Path) -> None:
    write_eval_subset(tmp_path / "eval", "pa", 2)
    (tmp_path / "eval" / "ta.jsonl").write_text("nope\n", encoding="utf-8")
    result = build(tmp_path)
    assert result.exit_code == 1, result.output
    assert "ta.jsonl, line 1" in result.output
    assert nothing_was_made(tmp_path)


@pytest.mark.parametrize("option", ["--out", "--site-out"])
def test_an_unwritable_folder_stops_it_before_any_speech(tmp_path: Path, option: str) -> None:
    write_eval_subset(tmp_path / "eval", "pa", 2)
    locked = tmp_path / "locked"
    locked.mkdir(mode=0o500)
    result = build(tmp_path, option, str(locked / "there"), langs="pa")
    assert result.exit_code == 1, result.output
    assert "Permission denied" in result.output
    assert "synthesising" not in result.output
    assert nothing_was_made(tmp_path)


def test_an_unknown_engine_is_the_first_thing_reported(tmp_path: Path) -> None:
    result = build(tmp_path, engine="fkae")
    assert result.exit_code == 1, result.output
    assert "unknown engine 'fkae'" in result.output
