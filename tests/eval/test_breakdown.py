"""Tests for the breakdown of the remaining errors by kind of sentence and clip."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import CliRunner

from polyglot_tts.eval.breakdown import (
    MIN_SENTENCES,
    Breakdown,
    break_down,
    load_language,
    render_breakdown,
)
from polyglot_tts.eval.cli import app as eval_app
from polyglot_tts.eval.metrics import utterance_cer, utterance_wer

SUMMARY = json.loads(Path("tests/fixtures/results/eval/uk.json").read_text(encoding="utf-8"))

Speak = Callable[[str, str], tuple[str, float]]


def sentences(digits: int = 12, plain: int = 18) -> list[str]:
    """Plain sentences and sentences with one number, all different."""
    letters = "abcdefghijklmnopqrstuvwxyz"
    return [f"слово {'я' * (i + 1)} 20{i:02d}" for i in range(digits)] + [
        f"речення {'ю' * (i + 1)} {'ж' * (letters.index(letters[i]) + 1)}" for i in range(plain)
    ]


def perfect(system: str, text: str) -> tuple[str, float]:
    return text, 10.0


def drops_numbers(system: str, text: str) -> tuple[str, float]:
    """Only the fine-tuned model loses the numbers."""
    if system != "ft":
        return text, 10.0
    return " ".join(word for word in text.split() if not word.isdigit()), 10.0


def write_language(
    root: Path, texts: list[str], speak: Speak, lang: str = "uk", **summary: object
) -> tuple[Path, Path]:
    results, items = root / "results", root / "items"
    results.mkdir(parents=True, exist_ok=True)
    items.mkdir(parents=True, exist_ok=True)
    rows, item_rows = [], []
    for index, text in enumerate(texts):
        utt_id = f"u{index:03d}"
        item_rows.append(
            {
                "utt_id": utt_id,
                "lang": lang,
                "fleurs_id": index,
                "text": text,
                "text_norm": text,
                "gt_audio_path": f"{utt_id}.wav",
                "english": "",
            }
        )
        for system in ("gt", "base", "ft"):
            heard, seconds = speak(system, text)
            rows.append(
                {
                    "utt_id": utt_id,
                    "lang": lang,
                    "system": system,
                    "cer": utterance_cer(text, heard),
                    "wer": utterance_wer(text, heard),
                    "duration_s": seconds,
                    "hypothesis_norm": heard,
                }
            )
    for path, content in (
        (items / f"{lang}.jsonl", item_rows),
        (results / f"{lang}.utts.jsonl", rows),
    ):
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in content), encoding="utf-8"
        )
    (results / f"{lang}.json").write_text(
        json.dumps({**SUMMARY, "lang": lang, **summary}), encoding="utf-8"
    )
    return results, items


def analyse(root: Path, texts: list[str], speak: Speak, lang: str = "uk") -> Breakdown:
    return break_down(load_language(lang, *write_language(root, texts, speak, lang)))


def test_lost_numbers_show_up_in_the_sentences_with_digits(tmp_path: Path) -> None:
    result = analyse(tmp_path, sentences(), drops_numbers)
    digits = result.digits["ft"]
    assert (digits.n_with, digits.n_without) == (12, 18)
    assert digits.with_cer is not None and digits.without_cer is not None
    assert digits.with_cer.value > 0.2
    assert digits.without_cer.value == 0.0
    assert digits.difference is not None and digits.difference.clear
    assert digits.beyond_recordings is not None
    assert digits.beyond_recordings.value == pytest.approx(digits.difference.value)
    assert digits.adds is not None and 0 < digits.adds.value < digits.with_cer.value
    assert result.numbers["gt"].kept == result.numbers["gt"].total == 12
    assert result.numbers["ft"].kept == 0


def test_none_of_a_few_numbers_is_not_certainly_none(tmp_path: Path) -> None:
    """Resampling 0 of 12 always gives 0, but up to a quarter could still arrive."""
    result = analyse(tmp_path, sentences(), drops_numbers)
    share = result.numbers["ft"].share
    assert share is not None
    assert (share.value, share.low) == (0.0, 0.0)
    assert share.high == pytest.approx(1 - 0.025 ** (1 / 12))
    everything = result.numbers["gt"].share
    assert everything is not None
    assert everything.low == pytest.approx(0.025 ** (1 / 12))
    assert everything.high == 1.0
    below = result.numbers["ft"].below_recordings
    assert below is not None and below.value == 1.0
    assert below.low == pytest.approx(1 - 2**0.5 * (1 - 0.025 ** (1 / 12)))
    assert below.high == 1.0


def test_a_fault_of_the_recogniser_is_not_blamed_on_the_model(tmp_path: Path) -> None:
    """The same loss in the real recordings leaves nothing beyond them."""
    result = analyse(tmp_path, sentences(), lambda _, text: drops_numbers("ft", text))
    digits = result.digits["ft"]
    assert digits.difference is not None and digits.difference.clear
    assert digits.beyond_recordings is not None
    assert digits.beyond_recordings.value == pytest.approx(0.0)
    assert not digits.beyond_recordings.clear


def test_too_few_sentences_give_no_number(tmp_path: Path) -> None:
    few = MIN_SENTENCES - 1
    result = analyse(tmp_path, sentences(digits=few), drops_numbers)
    digits = result.digits["ft"]
    assert digits.n_with == few
    assert digits.with_cer is None
    assert digits.difference is None
    assert digits.beyond_recordings is None
    assert digits.adds is None
    assert "too few" in render_breakdown([result])


def test_a_difference_within_chance_is_not_called_one(tmp_path: Path) -> None:
    def one_slip_each(system: str, text: str) -> tuple[str, float]:
        return "х" + text[1:], 10.0

    texts = [f"{'я' * 10}{i:02d}" for i in range(12)] + ["ю" * 12] * 12
    result = analyse(tmp_path, texts, one_slip_each)
    difference = result.digits["ft"].difference
    assert difference is not None and not difference.clear
    assert "not clear" in render_breakdown([result])


def test_clips_are_judged_against_the_real_recording(tmp_path: Path) -> None:
    """Short alone isn't cut off: the sentence has to be damaged as well."""
    texts = sentences()

    def speak(system: str, text: str) -> tuple[str, float]:
        place = texts.index(text)
        if system != "ft" or place > 3:
            return text, 10.0
        if place < 2:
            return text[:3], 5.9
        return text, 5.9 if place == 2 else 20.1

    clips = analyse(tmp_path, texts, speak).clips["ft"]
    assert (clips.n, clips.under_60, clips.cut_off, clips.over_200) == (30, 3, 2, 1)
    assert clips.cut_off_share is not None and clips.cut_off_share.value == pytest.approx(1.0)
    whole = analyse(tmp_path, texts, drops_numbers)
    assert whole.clips["ft"].cut_off_share is None
    assert "| 0 | 0 | 0 | none |" in render_breakdown([whole])


def test_old_transcripts_are_named_and_tamil_only_where_it_is_shown(tmp_path: Path) -> None:
    ukrainian = analyse(tmp_path, sentences(), perfect)
    tamil = analyse(tmp_path, sentences(), perfect, "ta")
    assert "check for loops" in render_breakdown([ukrainian])
    assert "Tamil" not in render_breakdown([ukrainian])
    assert "Tamil" in render_breakdown([ukrainian, tamil])


def test_length_thirds_and_kinds_of_errors(tmp_path: Path) -> None:
    def loses_the_end_of_long_ones(system: str, text: str) -> tuple[str, float]:
        return (text[:12] if system == "ft" else text), 10.0

    texts = ["я" * (i + 5) for i in range(30)]
    result = analyse(tmp_path, texts, loses_the_end_of_long_ones)
    length = result.length["ft"]
    assert [third.n for third in length.thirds] == [10, 10, 10]
    assert [third.chars for third in length.thirds] == [(5, 14), (15, 24), (25, 34)]
    assert length.difference is not None and length.difference.value > 0.4
    kinds = result.kinds["ft"]
    assert kinds.wrong.value == kinds.extra.value == 0.0
    assert kinds.missing.value == pytest.approx(kinds.cer.value)


def test_errors_only_in_spaces_disappear_without_spaces(tmp_path: Path) -> None:
    result = analyse(tmp_path, sentences(), lambda _, text: (text.replace(" ", ""), 10.0))
    kinds = result.kinds["gt"]
    assert kinds.cer.value > 0
    assert kinds.without_spaces.value == 0.0


def test_latin_words_are_only_a_group_where_the_script_is_another(tmp_path: Path) -> None:
    texts = [f"слово wifi {'я' * (i + 1)}" for i in range(10)] + sentences(0, 12)
    assert analyse(tmp_path / "uk", texts, perfect).latin["ft"].n_with == 10
    assert analyse(tmp_path / "ro", ["un cuvant"] * 12, perfect, "ro").latin == {}


def test_seeds_of_one_sentence_count_as_one_sentence(tmp_path: Path) -> None:
    results, items = write_language(tmp_path, sentences(), drops_numbers)
    path = results / "uk.utts.jsonl"
    once = break_down(load_language("uk", results, items))
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    again = [{**row, "seed_index": 1} for row in rows if row["system"] != "gt"]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows + again), encoding="utf-8")
    twice = break_down(load_language("uk", results, items))
    assert twice.digits["ft"] == once.digits["ft"]
    assert twice.clips["ft"].n == 60


def test_sentences_that_do_not_belong_to_the_results_are_refused(tmp_path: Path) -> None:
    results, items = write_language(tmp_path, sentences(), drops_numbers)
    path = items / "uk.jsonl"
    path.write_text(path.read_text(encoding="utf-8").replace("слово", "мова"), encoding="utf-8")
    with pytest.raises(ValueError, match="u000"):
        load_language("uk", results, items)


def test_a_missing_clip_is_refused(tmp_path: Path) -> None:
    results, items = write_language(tmp_path, sentences(), perfect)
    path = results / "uk.utts.jsonl"
    path.write_text("\n".join(path.read_text(encoding="utf-8").splitlines()[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match="ft"):
        load_language("uk", results, items)


def test_a_recording_without_a_length_is_refused(tmp_path: Path) -> None:
    results, items = write_language(tmp_path, sentences(), lambda _, text: (text, 0.0))
    with pytest.raises(ValueError, match="u000 has no length"):
        load_language("uk", results, items)


def run(results: Path, items: Path, *more: str) -> tuple[int, str]:
    command = ["errors", "--results", str(results), "--items-dir", str(items), *more]
    outcome = CliRunner().invoke(eval_app, command)
    return outcome.exit_code, outcome.output


def test_the_command_writes_the_same_page_every_time(tmp_path: Path) -> None:
    results, items = write_language(tmp_path, sentences(), drops_numbers)
    pages = [tmp_path / "first.md", tmp_path / "second.md"]
    for page in pages:
        code, output = run(results, items, "--out", str(page))
        assert code == 0, output
    text = pages[0].read_text(encoding="utf-8")
    assert text == pages[1].read_text(encoding="utf-8")
    assert "| uk | fine-tuned | 12 / 18 |" in text
    assert "stop rule" in text
    code, output = run(results, items)
    assert code == 0
    assert output.strip() == text.strip()


def test_the_command_refuses_to_mix_stop_rules(tmp_path: Path) -> None:
    write_language(tmp_path, sentences(), perfect, repetition_stop=3)
    results, items = write_language(tmp_path, sentences(), perfect, "ta", repetition_stop=2)
    code, output = run(results, items)
    assert code == 1
    assert "stop rule" in output


def test_the_command_says_what_is_missing(tmp_path: Path) -> None:
    results, items = write_language(tmp_path, sentences(), perfect)
    assert run(results, items, "--langs", "xx")[0] == 2
    assert run(results, tmp_path / "nowhere")[0] == 1
    assert run(tmp_path / "nowhere", items)[0] == 1
