"""Scoring that was cut off carries on with the clips that aren't scored yet."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from polyglot_tts.eval.runner import ScoreCache, ScorerSet, run_evaluation
from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.types import Audio
from tests.eval.test_runner import make_context, make_items


class CountingAsr:
    name = "counting"
    model = "m"
    revision = "n/a"

    def __init__(self, stop_after: int | None = None, fail_on: str = "") -> None:
        self.keys: list[str] = []
        self.stop_after = stop_after
        self.fail_on = fail_on

    def transcribe(self, audio: Audio, language: str | None, *, key: str | None = None) -> str:
        if self.stop_after is not None and len(self.keys) >= self.stop_after:
            raise KeyboardInterrupt
        assert key is not None
        self.keys.append(key)
        if self.fail_on and self.fail_on in key:
            raise RuntimeError("out of memory")
        return f"text of {key}"


def score(tmp_path: Path, asr: CountingAsr, *, settings: str = "a", n: int = 3) -> Any:
    tmp_path.mkdir(exist_ok=True)
    return run_evaluation(
        make_items(tmp_path, n),
        context=make_context(),
        synthesizer_factory=FakeSynthesizer,
        scorers=ScorerSet(asr=asr),
        systems=("gt", "base", "ft"),
        audio_root=tmp_path / "audio",
        seeds=2,
        score_cache=ScoreCache(tmp_path / "partial.jsonl", settings),
    )


def test_a_restart_scores_only_what_is_missing_and_gives_the_same_result(tmp_path: Path) -> None:
    _, expected = score(tmp_path / "whole", CountingAsr())
    first = CountingAsr(stop_after=7)
    with pytest.raises(KeyboardInterrupt):
        score(tmp_path / "cut", first)
    second = CountingAsr()
    _, rows = score(tmp_path / "cut", second)
    assert len(first.keys) == 7 and len(second.keys) == 15 - 7
    assert not set(first.keys) & set(second.keys)
    assert rows == expected


def test_a_line_that_was_cut_off_is_scored_again(tmp_path: Path) -> None:
    score(tmp_path, CountingAsr())
    path = tmp_path / "partial.jsonl"
    path.write_text(path.read_text(encoding="utf-8")[:-20], encoding="utf-8")
    again = CountingAsr()
    score(tmp_path, again)
    assert len(again.keys) == 1
    last = CountingAsr()
    score(tmp_path, last)
    assert last.keys == []


def test_other_settings_or_another_clip_are_scored_again(tmp_path: Path) -> None:
    score(tmp_path, CountingAsr())
    other = CountingAsr()
    score(tmp_path, other, settings="b")
    assert len(other.keys) == 15
    clip = next((tmp_path / "audio").rglob("base/*.wav"))
    longer = next(path for path in (tmp_path / "audio").rglob("ft/*.wav"))
    clip.write_bytes(longer.read_bytes()[:-2000])
    changed = CountingAsr()
    score(tmp_path, changed, settings="b")
    assert len(changed.keys) == 1


def test_a_clip_whose_scoring_failed_is_tried_again(tmp_path: Path) -> None:
    items = 3
    with pytest.raises(ValueError, match="scorer failures"):
        score(tmp_path, CountingAsr(fail_on="base/"), n=items)
    again = CountingAsr()
    _, rows = score(tmp_path, again, n=items)
    assert len(again.keys) == 2 * items and all(key.startswith("base/") for key in again.keys)
    assert not [row for row in rows if row.scorer_error]
