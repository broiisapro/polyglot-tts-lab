"""Common Voice v27 preparation (FR-1.2).

A synthetic archive is built in `tmp_path`; nothing here touches the network
and no real Common Voice text or audio is used.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import types
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import typer
from typer.testing import CliRunner

from polyglot_tts.config import LanguageConfig, load_language_config
from polyglot_tts.data import cli as data_cli
from polyglot_tts.data import cv
from polyglot_tts.data.filters import cv_rejection_reasons
from polyglot_tts.schemas import ManifestRow
from polyglot_tts.types import Audio
from tests.data.cv_fixtures import cv_row, write_cv_archive
from tests.fixtures.synth import silence

REPO_ROOT = Path(__file__).resolve().parents[2]
UK_CONFIG_PATH = REPO_ROOT / "configs" / "languages" / "uk.yaml"
RAW_CLIENT_IDS = {f"raw-client-{index:03d}" for index in range(60)}


def _uk_config(*, train_hours: float | None = None) -> LanguageConfig:
    config = load_language_config(UK_CONFIG_PATH)
    if train_hours is None:
        return config
    return config.model_copy(update={"train_hours": train_hours})


def _jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _good_rows(count: int, *, speakers: int | None = None) -> list[dict[str, object]]:
    rows = []
    for index in range(count):
        speaker = (
            f"raw-client-{index:03d}" if speakers is None else f"raw-client-{index % speakers:03d}"
        )
        rows.append(cv_row(index, speaker=speaker))
    return rows


def test_read_cv_clips_reads_validated_tsv(tmp_path: Path) -> None:
    root = write_cv_archive(tmp_path / "cv-corpus-27.0-2026-09-11" / "uk", _good_rows(3))
    archive = cv.find_archive_root(tmp_path)
    assert archive == root
    clips = cv.read_cv_clips(archive, cv_locale="uk")
    assert [clip.path for clip in clips] == sorted(clip.path for clip in clips)
    assert all(clip.duration_ms == 3000 for clip in clips)
    assert clips[0].client_id == "raw-client-000"
    assert clips[0].locale == "uk"
    assert clips[0].up_votes == 2


def test_read_cv_clips_falls_back_to_split_tsvs(tmp_path: Path) -> None:
    archive = tmp_path / "uk"
    rows = _good_rows(4)
    for index, row in enumerate(rows):
        row["path"] = f"common_voice_uk_{300000 + index}.mp3"
    write_cv_archive(archive, rows[:2], tsv_name="train.tsv")
    write_cv_archive(archive, [rows[0], rows[2]], tsv_name="dev.tsv")
    write_cv_archive(archive, rows[3:], tsv_name="test.tsv")
    clips = cv.read_cv_clips(archive, cv_locale="uk")
    assert len(clips) == 4
    assert [clip.path for clip in clips] == sorted(clip.path for clip in clips)


def test_read_cv_clips_preserves_quote_characters(tmp_path: Path) -> None:
    """Common Voice TSVs are not CSV-quoted; `"` and `'` are literal text.

    A sentence starting with `"` (an odd number of double quotes) makes the
    default CSV quoting swallow every following row, which is the real vi
    archive failure. The reader must keep all rows and both quote characters.
    """
    sentences = [
        "Перше речення без лапок для перевірки",
        '"Друге речення починається з лапки',
        "Третє речення з 'одинарними' лапками всередині",
        "Четверте речення після лапки",
    ]
    rows = [
        {**cv_row(index, speaker=f"raw-client-{index:03d}"), "sentence": text}
        for index, text in enumerate(sentences)
    ]
    archive = write_cv_archive(tmp_path / "uk", rows)
    clips = cv.read_cv_clips(archive, cv_locale="uk")
    assert len(clips) == len(sentences)
    by_path = {clip.path: clip.sentence for clip in clips}
    assert [by_path[f"common_voice_uk_{100000 + index}.mp3"] for index in range(4)] == sentences


def test_read_cv_clips_rejects_wrong_locale(tmp_path: Path) -> None:
    archive = write_cv_archive(tmp_path / "vi", _good_rows(1), locale="vi")
    with pytest.raises(ValueError, match="locale"):
        cv.read_cv_clips(archive, cv_locale="uk")


def test_read_cv_clips_requires_clip_durations(tmp_path: Path) -> None:
    archive = write_cv_archive(tmp_path / "uk", _good_rows(1), with_durations=False)
    with pytest.raises(ValueError, match="clip_durations"):
        cv.read_cv_clips(archive)


def test_rejection_reasons_cover_every_filter() -> None:
    filters = _uk_config().filters

    def reasons(**overrides: Any) -> list[str]:
        kwargs: dict[str, Any] = {
            "up_votes": 2,
            "down_votes": 0,
            "duration_s": 3.0,
            "text": "це тестове речення",
            "filters": filters,
        }
        kwargs.update(overrides)
        return cv_rejection_reasons(**kwargs)

    assert reasons() == []
    assert reasons(up_votes=1) == ["votes"]
    assert reasons(down_votes=1) == ["votes"]
    assert reasons(duration_s=1.5) == ["duration"]
    assert reasons(duration_s=14.0) == ["duration"]
    assert reasons(text="б") == ["text"]
    assert reasons(text="це речення 5 для тесту") == ["text"]
    assert reasons(text="я" * 201) == ["text"]
    assert reasons(duration_s=None) == ["missing-duration"]
    assert reasons(utmos=2.4) == ["utmos"]
    assert reasons(utmos=2.5) == []
    assert reasons(up_votes=1, utmos=1.0) == ["votes"]


def test_prepare_cv_filters_selects_and_writes(tmp_path: Path) -> None:
    rows = _good_rows(30)
    rows.extend(
        [
            {**cv_row(100, speaker="raw-client-reject", up_votes=1), "path": "reject_up.mp3"},
            {**cv_row(101, speaker="raw-client-reject", down_votes=1), "path": "reject_down.mp3"},
            {
                **cv_row(102, speaker="raw-client-reject", duration_s=1.5),
                "path": "reject_short.mp3",
            },
            {
                **cv_row(103, speaker="raw-client-reject", duration_s=14.0),
                "path": "reject_long.mp3",
            },
            {
                **cv_row(104, speaker="raw-client-reject", text="б"),
                "path": "reject_text.mp3",
            },
            {
                **cv_row(105, speaker="raw-client-reject", text="це речення 5 для тесту"),
                "path": "reject_digit.mp3",
            },
            {
                **cv_row(106, speaker="raw-client-reject", text="я" * 201),
                "path": "reject_chars.mp3",
            },
            {
                **cv_row(107, speaker="raw-client-reject", duration_s=11.5),
                "path": "reject_utmos.mp3",
            },
            {**cv_row(108, speaker="raw-client-reject"), "path": "reject_missing.mp3"},
        ]
    )
    archive = write_cv_archive(tmp_path / "uk", rows)
    (archive / "clips" / "reject_missing.mp3").unlink()

    def fake_utmos(audio: Audio) -> float:
        return 1.0 if audio.duration_s >= 11.0 else 4.0

    config = _uk_config()
    out_dir = tmp_path / "processed"
    result = cv.prepare_cv(
        config, archive, out_dir=out_dir, utmos=fake_utmos, speaker_salt="test-salt"
    )
    assert result.rejected == {
        "duration": 2,
        "missing-file": 1,
        "text": 3,
        "utmos": 1,
        "votes": 2,
    }
    assert result.over_cap == 0
    assert len(result.train_rows) == 10
    assert len(result.val_rows) == 20
    assert result.train_hours == pytest.approx(30 / 3600, abs=1e-6)
    assert result.val_hours == pytest.approx(60 / 3600, abs=1e-6)
    assert result.speakers == 10

    train_rows = [ManifestRow.model_validate(row) for row in _jsonl(out_dir / "uk" / "train.jsonl")]
    val_rows = [ManifestRow.model_validate(row) for row in _jsonl(out_dir / "uk" / "val.jsonl")]
    assert {row.utt_id for row in train_rows}.isdisjoint({row.utt_id for row in val_rows})
    assert {row.speaker_id for row in train_rows}.isdisjoint({row.speaker_id for row in val_rows})
    for row in train_rows + val_rows:
        assert row.lang == "uk"
        assert row.source == "cv-scs-27.0"
        assert row.sample_rate == 16000
        assert row.split in {"train", "val"}
        assert row.duration_s == pytest.approx(3.0, abs=0.1)
        assert Path(row.audio_path).is_file()
        assert row.utt_id.startswith("cv_uk_")
        client = "raw-client-" + row.utt_id.split("common_voice_uk_")[-1][-3:]
        assert row.speaker_id == hashlib.sha256(f"test-salt{client}".encode()).hexdigest()[:16]

    written = (out_dir / "uk" / "train.jsonl").read_text() + (
        out_dir / "uk" / "val.jsonl"
    ).read_text()
    assert all(client not in written for client in RAW_CLIENT_IDS)
    assert all(
        not any(client in path.name for client in RAW_CLIENT_IDS)
        for path in (out_dir / "uk" / "wav").iterdir()
    )


def test_prepare_cv_is_deterministic(tmp_path: Path) -> None:
    archive = write_cv_archive(tmp_path / "uk", _good_rows(30))
    config = _uk_config()
    first = cv.prepare_cv(
        config, archive, out_dir=tmp_path / "run1", utmos=lambda audio: 4.0, speaker_salt="s"
    )
    second = cv.prepare_cv(
        config, archive, out_dir=tmp_path / "run1", utmos=lambda audio: 4.0, speaker_salt="s"
    )
    assert len(first.train_rows) == len(second.train_rows)
    assert [row.model_dump() for row in first.train_rows] == [
        row.model_dump() for row in second.train_rows
    ]
    assert [row.model_dump() for row in first.val_rows] == [
        row.model_dump() for row in second.val_rows
    ]


def _recording_utmos() -> tuple[Callable[[Audio], float], list[tuple[float, float]]]:
    """A scorer that rejects every third call and records `(duration, score)`."""
    calls: list[tuple[float, float]] = []

    def scorer(audio: Audio) -> float:
        value = 1.0 if len(calls) % 3 == 2 else 4.0
        calls.append((audio.duration_s, value))
        return value

    return scorer, calls


def test_prepare_cv_bounds_utmos_scoring(tmp_path: Path) -> None:
    archive = write_cv_archive(tmp_path / "uk", _good_rows(120))
    train_hours = 0.01
    bound_s = 2.0 * train_hours * 3600.0

    scorer, calls = _recording_utmos()
    result = cv.prepare_cv(
        _uk_config(train_hours=train_hours),
        archive,
        out_dir=tmp_path / "processed",
        utmos=scorer,
        speaker_salt="s",
    )

    assert result.scored == len(calls)
    assert result.utmos_rejected == result.rejected["utmos"] == result.scored // 3
    assert 0 < result.scored < 120
    assert result.scored + result.unscored == 120
    assert result.unscored > 0
    val_bound_s = 20 * 3.0
    passed_s = sum(duration for duration, value in calls if value >= 2.5)
    assert passed_s >= val_bound_s + bound_s
    if calls[-1][1] >= 2.5:
        assert passed_s - calls[-1][0] < val_bound_s + bound_s


def test_prepare_cv_bounded_scoring_is_deterministic(tmp_path: Path) -> None:
    archive = write_cv_archive(tmp_path / "uk", _good_rows(60))
    config = _uk_config(train_hours=0.01)
    first_scorer, first_calls = _recording_utmos()
    first = cv.prepare_cv(
        config, archive, out_dir=tmp_path / "run", utmos=first_scorer, speaker_salt="s"
    )
    second_scorer, second_calls = _recording_utmos()
    second = cv.prepare_cv(
        config, archive, out_dir=tmp_path / "run", utmos=second_scorer, speaker_salt="s"
    )
    assert [duration for duration, _ in first_calls] == [duration for duration, _ in second_calls]
    assert first.scored == second.scored
    assert first.unscored == second.unscored
    assert [row.model_dump() for row in first.train_rows] == [
        row.model_dump() for row in second.train_rows
    ]
    assert [row.model_dump() for row in first.val_rows] == [
        row.model_dump() for row in second.val_rows
    ]


def test_prepare_cv_scores_selected_candidates_once_in_deterministic_order(tmp_path: Path) -> None:
    rows = []
    for index in range(60):
        row = cv_row(index, speaker=f"raw-client-{index:03d}", frequency_hz=300.0 + 17.0 * index)
        rows.append({**row, "path": f"common_voice_uk_{200000 + index}.mp3"})
    archive = write_cv_archive(tmp_path / "uk", rows)

    def run_scorer() -> tuple[Any, list[int]]:
        scored_indices: list[int] = []

        def scorer(audio: Audio) -> float:
            # The fixture tones are 3.0 s sines at 300 + 17 * index Hz, so a clip's
            # zero crossings are 6 * (300 + 17 * index) = 1800 + 102 * index.
            signs = np.signbit(audio.samples)
            crossings = int(np.count_nonzero(signs[1:] != signs[:-1]))
            scored_indices.append(round((crossings - 1800) / 102))
            return 4.0

        result = cv.prepare_cv(
            _uk_config(train_hours=0.01),
            archive,
            out_dir=tmp_path / "processed",
            utmos=scorer,
            speaker_salt="s",
        )
        return result, scored_indices

    result, scored_indices = run_scorer()
    repeat, repeat_indices = run_scorer()
    assert len(scored_indices) == result.scored
    assert len(set(scored_indices)) == result.scored
    assert all(0 <= index < 60 for index in scored_indices)
    assert result.scored + result.unscored == 60
    assert result.unscored > 0
    assert scored_indices == repeat_indices
    assert [row.model_dump() for row in result.train_rows] == [
        row.model_dump() for row in repeat.train_rows
    ]
    assert [row.model_dump() for row in result.val_rows] == [
        row.model_dump() for row in repeat.val_rows
    ]


def _selection_clip(path: str, speaker: str, *, duration_s: float = 4.0) -> cv.CvClip:
    return cv.CvClip(
        client_id=speaker,
        path=path,
        sentence="synthetic fixture sentence",
        up_votes=2,
        down_votes=0,
        locale="uk",
        duration_ms=int(duration_s * 1000),
    )


def _clip_paths(items: list[tuple[cv.CvClip, float]]) -> list[str]:
    return [clip.path for clip, _ in items]


def _speaker_of(clip: cv.CvClip) -> str:
    return clip.client_id


def _heavy_speaker_selection() -> list[tuple[cv.CvClip, float]]:
    """30 heavy speakers with 20 clips each plus 200 single-clip speakers.

    The old per-clip val sample almost always touched a heavy speaker and then
    removed all of its clips from train; this fixture is the real uk/ro
    shrinkage at unit scale (train fell to 76.5 % of the selected hours before
    the fix, with nine heavy speakers discarded).
    """
    selected: list[tuple[cv.CvClip, float]] = []
    for index in range(30):
        speaker = f"heavy-{index}"
        selected.extend(
            (_selection_clip(f"heavy_{index}_{clip}.mp3", speaker), 4.0) for clip in range(20)
        )
    selected.extend(
        (_selection_clip(f"light_{index}.mp3", f"light-{index}"), 4.0) for index in range(200)
    )
    return selected


def test_split_cv_selection_keeps_heavy_speakers_in_train() -> None:
    """Whole-speaker val keeps the heavy speakers in training."""
    selected = _heavy_speaker_selection()
    train, val = cv.split_cv_selection(selected, seed=1337, speaker_id_of=_speaker_of)
    selected_hours = sum(duration for _, duration in selected) / 3600.0
    train_hours = sum(duration for _, duration in train) / 3600.0
    assert len(val) == 20
    assert len(train) + len(val) == len(selected)
    assert train_hours >= 0.9 * selected_hours
    assert set(_speaker_of(clip) for clip, _ in val) <= {f"light-{index}" for index in range(200)}
    assert {_speaker_of(clip) for clip, _ in train}.isdisjoint(
        {_speaker_of(clip) for clip, _ in val}
    )
    assert set(_clip_paths(train)).isdisjoint(_clip_paths(val))
    assert set(_clip_paths(train)) | set(_clip_paths(val)) == set(_clip_paths(selected))
    repeat_train, repeat_val = cv.split_cv_selection(selected, seed=1337, speaker_id_of=_speaker_of)
    assert _clip_paths(repeat_train) == _clip_paths(train)
    assert _clip_paths(repeat_val) == _clip_paths(val)


def test_split_cv_selection_val_reaches_two_percent_minimum_twenty() -> None:
    """A large selection's val holds 2 % (min 20) of clips, never half a speaker."""
    rng = random.Random(7)
    selected: list[tuple[cv.CvClip, float]] = []
    for speaker_index in range(40):
        clips = rng.randint(1, 6)
        for clip_index in range(clips):
            selected.append(
                (
                    _selection_clip(
                        f"s{speaker_index:02d}_{clip_index}.mp3", f"speaker-{speaker_index}"
                    ),
                    3.0,
                )
            )
    by_speaker = Counter(_speaker_of(clip) for clip, _ in selected)
    train, val = cv.split_cv_selection(selected, seed=1337, speaker_id_of=_speaker_of)
    assert len(val) >= max(20, round(0.02 * len(selected)))
    assert {_speaker_of(clip) for clip, _ in train}.isdisjoint(
        {_speaker_of(clip) for clip, _ in val}
    )
    val_speaker_counts = Counter(_speaker_of(clip) for clip, _ in val)
    for speaker, count in val_speaker_counts.items():
        assert count == by_speaker[speaker]
    train_speakers = {_speaker_of(clip) for clip, _ in train}
    assert max(val_speaker_counts.values()) <= min(by_speaker[s] for s in train_speakers)


def test_split_cv_selection_leaves_a_small_selection_in_train() -> None:
    selected = [
        (_selection_clip(f"tiny_{index}.mp3", f"speaker-{index}"), 3.0) for index in range(5)
    ]
    train, val = cv.split_cv_selection(selected, seed=1337, speaker_id_of=_speaker_of)
    assert len(train) == 1
    assert len(val) == 4


def test_top_up_train_fills_the_budget_without_touching_val_speakers() -> None:
    train = [(_selection_clip("train_0.mp3", "speaker-train"), 3.0)]
    pool = [(_selection_clip(f"pool_{index}.mp3", f"speaker-{index}"), 3.0) for index in range(20)]
    topped = cv.top_up_train(
        train,
        pool,
        train_hours=0.01,
        cap=2,
        exclude_speakers={"speaker-5"},
        speaker_id_of=_speaker_of,
    )
    assert sum(duration for _, duration in topped) == pytest.approx(0.01 * 3600)
    assert _clip_paths(topped) == [
        "train_0.mp3",
        *[f"pool_{index}.mp3" for index in (0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11)],
    ]
    assert "pool_5.mp3" not in _clip_paths(topped)


def test_top_up_train_respects_the_speaker_cap() -> None:
    train = [(_selection_clip("train_0.mp3", "speaker-train"), 3.0)]
    pool = [(_selection_clip(f"heavy_{index}.mp3", "speaker-heavy"), 3.0) for index in range(10)]
    pool.extend(
        (_selection_clip(f"light_{index}.mp3", f"speaker-{index}"), 3.0) for index in range(5)
    )
    topped = cv.top_up_train(
        train,
        pool,
        train_hours=0.01,
        cap=2,
        exclude_speakers=set(),
        speaker_id_of=_speaker_of,
    )
    counts = Counter(_speaker_of(clip) for clip, _ in topped)
    assert counts["speaker-heavy"] == 2
    assert sum(duration for _, duration in topped) == pytest.approx(24.0)


def test_prepare_cv_tops_up_train_to_budget(tmp_path: Path) -> None:
    """The speaker-disjoint split plus top-up reaches the 0.01 h budget."""
    archive = write_cv_archive(tmp_path / "uk", _good_rows(40))
    result = cv.prepare_cv(
        _uk_config(train_hours=0.01),
        archive,
        out_dir=tmp_path / "processed",
        utmos=lambda audio: 4.0,
        speaker_salt="s",
    )
    assert result.utmos_rejected == 0
    assert len(result.train_rows) == 12
    assert result.train_hours >= 0.01
    assert result.train_hours < 0.011
    assert len(result.val_rows) == 20
    train_speakers = {row.speaker_id for row in result.train_rows}
    val_speakers = {row.speaker_id for row in result.val_rows}
    assert train_speakers.isdisjoint(val_speakers)
    assert {row.utt_id for row in result.train_rows}.isdisjoint(
        {row.utt_id for row in result.val_rows}
    )
    assert set(row.split for row in result.train_rows) == {"train"}
    assert set(row.split for row in result.val_rows) == {"val"}


def test_prepare_cv_caps_prolific_speakers(tmp_path: Path) -> None:
    rows = []
    for index in range(30):
        speaker = f"raw-client-{index % 5:03d}"
        rows.append(
            {**cv_row(index, speaker=speaker), "path": f"common_voice_uk_{200000 + index}.mp3"}
        )
    archive = write_cv_archive(tmp_path / "uk", rows)
    # train_hours=0.015 puts the 2 x train_hours UTMOS bound above the 90 s of
    # candidates, so every clip is scored and only the cap can reject clips.
    result = cv.prepare_cv(
        _uk_config(train_hours=0.015),
        archive,
        out_dir=tmp_path / "processed",
        utmos=lambda audio: 4.0,
        speaker_salt="s",
    )
    assert result.scored == 30
    assert result.unscored == 0
    assert result.over_cap == 5
    assert len(result.train_rows) == 1
    assert len(result.val_rows) == 24
    train_speakers = {row.speaker_id for row in result.train_rows}
    val_speakers = {row.speaker_id for row in result.val_rows}
    assert train_speakers.isdisjoint(val_speakers)
    assert all(
        sum(1 for row in result.train_rows if row.speaker_id == speaker) == 1
        for speaker in train_speakers
    )
    assert all(
        sum(1 for row in result.val_rows if row.speaker_id == speaker) == 6
        for speaker in val_speakers
    )


def test_cli_prep_cv_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    archive = write_cv_archive(tmp_path / "uk", _good_rows(30))
    monkeypatch.setattr(data_cli, "_utmos_scorer", lambda device="cpu": lambda audio: 4.0)
    runner = CliRunner()
    result = runner.invoke(
        data_cli.app,
        [
            "prep-cv",
            "--lang",
            "uk",
            "--archive",
            str(archive),
            "--out-dir",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "CV uk: train=10 val=20 hours=0.01 speakers=10" in result.output
    assert "cap-skipped=0" in result.output
    assert "scored=30 utmos-rejected=0 unscored=0" in result.output


def test_cli_prep_cv_forwards_device(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    archive = write_cv_archive(tmp_path / "uk", _good_rows(30))
    devices: list[str] = []

    def factory(device: str = "cpu") -> Callable[[Audio], float]:
        devices.append(device)
        return lambda audio: 4.0

    monkeypatch.setattr(data_cli, "_utmos_scorer", factory)
    runner = CliRunner()
    for extra in (["--device", "mps"], []):
        result = runner.invoke(
            data_cli.app,
            [
                "prep-cv",
                "--lang",
                "uk",
                "--archive",
                str(archive),
                "--out-dir",
                str(tmp_path / "out"),
                *extra,
            ],
        )
        assert result.exit_code == 0, result.output
    assert devices == ["mps", "cpu"]


def test_utmos_scorer_returns_bound_score(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[Any] = []

    class FakeUtmosScorer:
        name = "utmos"

        def __init__(self, device: str = "cpu") -> None:
            self.device = device
            self.scored: list[Audio] = []
            created.append(self)

        def score(self, audio: Audio) -> float:
            self.scored.append(audio)
            return 4.25

    module = types.ModuleType("polyglot_tts.eval.utmos")
    module.UtmosScorer = FakeUtmosScorer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "polyglot_tts.eval.utmos", module)

    scorer = data_cli._utmos_scorer("mps")
    assert callable(scorer)
    assert len(created) == 1
    assert created[0].device == "mps"
    audio = silence(1.0)
    assert scorer(audio) == pytest.approx(4.25)
    assert created[0].scored[0] is audio


def test_utmos_error_is_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "polyglot_tts.eval.utmos", None)
    with pytest.raises(typer.BadParameter, match="UTMOS"):
        data_cli._utmos_scorer()
