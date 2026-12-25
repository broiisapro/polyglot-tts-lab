"""Tests for the comparison of each model with the real recordings."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from polyglot_tts.eval.against_recordings import (
    RecordingComparison,
    compare_with_recordings,
    loudness_range,
    near_spelling,
    render_comparison,
)
from polyglot_tts.eval.breakdown import load_language
from tests.eval.test_breakdown import Speak, perfect, run, sentences, write_language

LONG = [f"{'абвгдежз' * 3} {'ийклмноп' * 2} {i:02d}" for i in range(30)]


def compare(
    root: Path, texts: list[str], speak: Speak, lang: str = "uk", listen: bool = False
) -> RecordingComparison:
    results = load_language(lang, *write_language(root, texts, speak, lang))
    return compare_with_recordings(results, listen=listen)


def spoil(text: str, letters: int) -> str:
    return "щ" * letters + text[letters:]


def test_a_model_that_beats_the_recordings_is_shown_as_ahead(tmp_path: Path) -> None:
    def speak(system: str, text: str) -> tuple[str, float]:
        return spoil(text, 6) if system == "gt" else text, 10.0

    ahead = compare(tmp_path, LONG, speak).systems["ft"]
    assert ahead.difference.clear and ahead.difference.value < 0
    assert (ahead.better, ahead.equal, ahead.worse) == (30, 0, 0)


def test_a_lead_from_five_sentences_disappears_without_them(tmp_path: Path) -> None:
    def speak(system: str, text: str) -> tuple[str, float]:
        return spoil(text, 20) if system == "gt" and text in LONG[:5] else text, 10.0

    ahead = compare(tmp_path, LONG, speak).systems["ft"]
    assert ahead.difference.value < 0
    assert ahead.without_best == pytest.approx(0.0)


def test_a_transcript_that_stops_early_is_counted_and_left_out(tmp_path: Path) -> None:
    def speak(system: str, text: str) -> tuple[str, float]:
        return text[:-10] if system == "gt" and text in LONG[:8] else text, 10.0

    found = compare(tmp_path, LONG, speak)
    assert found.transcripts["gt"].without_end == 8
    assert found.transcripts["ft"].without_end == 0
    ahead = found.systems["ft"]
    assert ahead.difference.value < 0
    assert ahead.n_complete == 22
    assert ahead.complete is not None and ahead.complete.value == pytest.approx(0.0)


def test_an_error_in_the_last_word_is_not_a_missing_end(tmp_path: Path) -> None:
    found = compare(tmp_path, LONG, lambda _, text: (text[:-2] + "щщ", 10.0))
    assert found.transcripts["ft"].without_end == 0


def test_near_spellings_are_counted_as_equal_only_in_their_own_column(tmp_path: Path) -> None:
    texts = [f"ਵਿੱਚ {'ਕ' * (i + 1)}" for i in range(12)]
    found = compare(tmp_path, texts, lambda _, text: (text.replace("ਵਿੱਚ", "ਵੀਚ"), 10.0), "pa")
    heard = found.transcripts["ft"]
    assert heard.cer.value > 0
    assert heard.near_cer is not None and heard.near_cer.value == 0.0


def test_near_spellings_keep_real_differences_apart() -> None:
    assert near_spelling("ਅੰਦਰ", "pa") == near_spelling("ਅਂਦਰ", "pa")
    assert near_spelling("ਕਾਰ", "pa") != near_spelling("ਗਾਰ", "pa")
    assert near_spelling("বেশি", "bn") == near_spelling("বেশী", "bn")
    assert near_spelling("কাল", "bn") != near_spelling("গাল", "bn")


def test_languages_without_a_list_of_near_spellings_say_so(tmp_path: Path) -> None:
    found = compare(tmp_path, LONG, perfect)
    assert found.transcripts["ft"].near_cer is None
    assert "no list" in render_comparison([found])


def test_letters_of_another_script_are_counted(tmp_path: Path) -> None:
    def speak(system: str, text: str) -> tuple[str, float]:
        return (text + " abc" if system == "ft" else text), 10.0

    found = compare(tmp_path, LONG, speak)
    assert found.transcripts["ft"].other_script == 90
    assert found.transcripts["gt"].other_script == 0


def test_fast_recordings_are_separated_from_slow_ones(tmp_path: Path) -> None:
    """The recogniser fails on the ten fastest recordings only."""

    def speak(system: str, text: str) -> tuple[str, float]:
        fast = text in LONG[:10]
        if system != "gt":
            return text, 5.0
        return (spoil(text, 12), 3.0) if fast else (text, 10.0 + LONG.index(text))

    pace = compare(tmp_path, LONG, speak).by_pace
    assert [group.n for group in pace] == [10, 10, 10]
    slow, _, fast = pace
    assert slow.low < slow.high < fast.low
    assert fast.recordings.value > 0.2 and slow.recordings.value == 0.0
    assert fast.differences["ft"].clear and not slow.differences["ft"].clear


def tone(path: Path, background: float) -> None:
    """One second of silence and one of tone, with constant noise under both."""
    rng = np.random.default_rng(1)
    time = np.arange(32_000) / 16_000
    voice = np.where(time < 1, 0.0, 0.3 * np.sin(2 * np.pi * 200 * time))
    sf.write(path, voice + background * rng.standard_normal(len(time)), 16_000)


def test_a_noisy_recording_has_a_smaller_range(tmp_path: Path) -> None:
    clean, noisy = tmp_path / "clean.wav", tmp_path / "noisy.wav"
    tone(clean, 0.0005)
    tone(noisy, 0.05)
    assert loudness_range(clean) > loudness_range(noisy) + 20
    assert loudness_range(noisy) < 15


def write_recordings(items: Path, folder: Path, lang: str = "uk") -> None:
    """The first ten sentences get a noisy recording."""
    folder.mkdir()
    path = items / f"{lang}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for index, row in enumerate(rows):
        row["gt_audio_path"] = str(folder / f"{index}.wav")
        tone(folder / f"{index}.wav", 0.05 if index < 10 else 0.0001 * (index - 9))
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def noisy_ones_fail(system: str, text: str) -> tuple[str, float]:
    return spoil(text, 12) if system == "gt" and text in LONG[:10] else text, 10.0


def test_noisy_recordings_are_separated_from_clean_ones(tmp_path: Path) -> None:
    results, items = write_language(tmp_path, LONG, noisy_ones_fail)
    write_recordings(items, tmp_path / "audio")
    found = compare_with_recordings(load_language("uk", results, items), listen=True)
    assert found.by_range is not None
    noisy, _, clean = found.by_range
    assert noisy.high < clean.low
    assert noisy.differences["ft"].clear and noisy.differences["ft"].value < 0
    assert clean.differences["ft"].value == 0.0


def test_the_page_has_the_comparison_and_noise_only_on_request(tmp_path: Path) -> None:
    results, items = write_language(tmp_path, LONG, noisy_ones_fail)
    code, page = run(results, items)
    assert code == 0, page
    assert "## Compared with the real recordings" in page
    assert "loud and quiet parts" not in page
    write_recordings(items, tmp_path / "audio")
    code, page = run(results, items, "--recordings")
    assert code == 0, page
    assert "loud and quiet parts" in page


def test_a_missing_recording_is_named(tmp_path: Path) -> None:
    results, items = write_language(tmp_path, sentences(), perfect)
    code, output = run(results, items, "--recordings")
    assert code == 1
    assert "u000.wav" in output


def test_a_silent_recording_is_refused(tmp_path: Path) -> None:
    sf.write(tmp_path / "short.wav", np.zeros(10), 16_000)
    with pytest.raises(ValueError, match=r"short\.wav"):
        loudness_range(tmp_path / "short.wav")
