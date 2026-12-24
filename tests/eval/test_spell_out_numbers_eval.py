"""Evaluation passes on, records and keeps apart speech with numbers as words."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from polyglot_tts.eval import cli as eval_cli
from polyglot_tts.eval.breakdown import break_down, load_language, render_breakdown
from polyglot_tts.eval.cli import (
    DEFAULT_MODEL_CONFIG,
    DEFAULT_RECORDED_ASR,
    build_synthesizer_factory,
)
from polyglot_tts.eval.cli import app as eval_app
from polyglot_tts.eval.codeswitch import CodeSwitchResult
from polyglot_tts.eval.comparable import differences
from polyglot_tts.eval.report import render_report
from polyglot_tts.eval.runner import words_audio_root
from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.model import synth as synth_module
from polyglot_tts.schemas import EvalSummary
from tests.eval.test_breakdown import perfect, sentences, write_language

PA_ITEMS = Path("tests/fixtures/fleurs_mini/pa/eval.jsonl")
FIXTURE_RESULTS = Path("tests/fixtures/results")
OPTION = "--spell-out-numbers"


def model_config(tmp_path: Path, spell_out: bool) -> Path:
    path = tmp_path / f"model-{spell_out}.yaml"
    text = DEFAULT_MODEL_CONFIG.read_text(encoding="utf-8")
    assert "spell_out_numbers" not in text
    path.write_text(f"{text}\nspell_out_numbers: {str(spell_out).lower()}\n", encoding="utf-8")
    return path


def run(tmp_path: Path, name: str, *more: str) -> Path:
    out = tmp_path / f"{name}.json"
    outcome = CliRunner().invoke(
        eval_app,
        ["--lang", "pa", "--systems", "base", "--engine", "fake", "--asr", "recorded"]
        + ["--recorded-asr", str(DEFAULT_RECORDED_ASR), "--out", str(out)]
        + ["--audio-root", str(tmp_path / "audio"), *more],
    )
    assert outcome.exit_code == 0, outcome.output
    return out


@pytest.mark.parametrize(
    ("in_config", "options", "expected"),
    [
        (False, [], False),
        (False, [OPTION], True),
        (True, [], True),
        (True, ["--no-spell-out-numbers"], False),
    ],
)
def test_the_synthesizer_gets_the_setting_that_is_recorded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    in_config: bool,
    options: list[str],
    expected: bool,
) -> None:
    given: list[object] = []

    def factory(engine: str, **kwargs: object) -> object:
        given.append(kwargs.get("spell_out_numbers"))
        return lambda: FakeSynthesizer()

    monkeypatch.setattr(eval_cli, "build_synthesizer_factory", factory)
    config = ["--model-config", str(model_config(tmp_path, in_config))]
    out = run(tmp_path, "pa", "--items", str(PA_ITEMS), *config, *options)
    summary = EvalSummary.model_validate_json(out.read_text(encoding="utf-8"))
    assert given == [summary.spell_out_numbers] == [expected]


@pytest.mark.parametrize("asked", [True, False])
def test_the_real_engine_is_built_with_the_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, asked: bool
) -> None:
    """Checked at the constructor, where the synthesizer itself reads it."""
    built: list[object] = []

    class Stub(synth_module.ChatterboxSynth):
        def __init__(self, source: object, **kwargs: object) -> None:
            built.append((source.spell_out_numbers, kwargs["repetition_stop"]))  # type: ignore[attr-defined]

    monkeypatch.setattr(synth_module, "ChatterboxSynth", Stub)
    build_synthesizer_factory(
        "chatterbox",
        model_config_path=model_config(tmp_path, not asked),
        repetition_stop=3,
        spell_out_numbers=asked,
    )()
    assert built == [(asked, 3)]


def test_clips_with_words_and_with_digits_are_kept_apart(tmp_path: Path) -> None:
    run(tmp_path, "digits", "--items", str(PA_ITEMS))
    before = {path: path.stat().st_mtime_ns for path in tmp_path.rglob("*.wav")}
    run(tmp_path, "words", "--items", str(PA_ITEMS), OPTION)
    after = set(tmp_path.rglob("*.wav"))
    assert before and {path: path.stat().st_mtime_ns for path in before} == before
    words = after - set(before)
    assert len(words) == len(before)
    assert all("numbers-as-words" in path.parts for path in words)
    assert words_audio_root(tmp_path, False) == tmp_path


def test_the_code_switching_set_does_the_same(tmp_path: Path) -> None:
    more = ["--set", "codeswitch", "--allow-unreviewed"]
    items = tmp_path / "cs.jsonl"
    row = {
        "utt_id": "cs_pa_0001",
        "text": "ਮੈਨੂੰ <en>wifi</en> 20",
        "status": "reviewed",
        "reviewer": "x",
        "licence": "CC-BY-4.0",
    }
    items.write_text(json.dumps(row) + "\n", encoding="utf-8")
    recorded = tmp_path / "asr.json"
    recorded.write_text(
        json.dumps(
            {
                "backend": "recorded",
                "model": "synthetic",
                "language_forced": True,
                "entries": {"base/cs_pa_0001": {"language": "pa", "text": "ਮੈਨੂੰ wifi 20"}},
            }
        ),
        encoding="utf-8",
    )
    more += ["--items", str(items), "--recorded-asr", str(recorded)]
    found = [
        CodeSwitchResult.model_validate_json(
            run(tmp_path, name, *more, *options).read_text(encoding="utf-8")
        ).spell_out_numbers
        for name, options in (("digits", []), ("words", [OPTION]))
    ]
    assert found == [False, True]
    assert len(list(tmp_path.rglob("cs_pa_0001.wav"))) == 2


def with_words(path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**data, "spell_out_numbers": True}), encoding="utf-8")


def test_the_report_names_the_setting_and_refuses_a_mix(tmp_path: Path) -> None:
    results = tmp_path / "results"
    shutil.copytree(FIXTURE_RESULTS, results)
    assert "written as words" not in render_report(results)
    files = sorted((results / "eval").glob("*.json"))
    with_words(files[0])
    with pytest.raises(ValueError, match="numbers"):
        render_report(results)
    for path in files[1:]:
        with_words(path)
    assert "written as words" in render_report(results)


def test_the_seed_check_refuses_a_mix(tmp_path: Path) -> None:
    results = tmp_path / "results"
    shutil.copytree(FIXTURE_RESULTS, results)
    (results / "eval_seeds").mkdir()
    for lang in ("ta", "uk"):
        shutil.copy(results / "eval" / f"{lang}.json", results / "eval_seeds" / f"{lang}.json")
    with_words(results / "eval_seeds" / "uk.json")
    with pytest.raises(ValueError, match="numbers"):
        render_report(results)


def test_two_scorings_that_differ_in_it_are_not_comparable() -> None:
    summary = EvalSummary.model_validate_json(
        (FIXTURE_RESULTS / "eval" / "uk.json").read_text(encoding="utf-8")
    )
    words = summary.model_copy(update={"spell_out_numbers": True})
    assert differences(summary, summary) == []
    assert differences(summary, words) == ["way of speaking numbers"]


def test_the_error_breakdown_names_it_and_refuses_a_mix(tmp_path: Path) -> None:
    digits = break_down(load_language("uk", *write_language(tmp_path, sentences(), perfect)))
    folders = write_language(tmp_path, sentences(), perfect, "ta", spell_out_numbers=True)
    words = break_down(load_language("ta", *folders))
    assert "written as words" not in render_breakdown([digits])
    assert "written as words" in render_breakdown([words])
    with pytest.raises(ValueError, match="numbers"):
        render_breakdown([digits, words])
