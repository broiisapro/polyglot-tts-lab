"""Evaluation results record and isolate the repetition-stop rule."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from typer.testing import CliRunner

from polyglot_tts.audio import save_wav
from polyglot_tts.config import DEFAULT_REPETITION_STOP
from polyglot_tts.eval import cli as eval_cli
from polyglot_tts.eval.cli import DEFAULT_RECORDED_ASR, evaluate_language
from polyglot_tts.eval.cli import app as eval_app
from polyglot_tts.eval.runner import repetition_audio_root, run_evaluation
from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.schemas import EvalSummary
from polyglot_tts.types import Audio
from tests.eval.test_runner import load_fixture_items, make_context, make_scorers
from tests.fixtures.synth import sine

PA_ITEMS = Path("tests/fixtures/fleurs_mini/pa/eval.jsonl")
runner = CliRunner()


def test_run_evaluation_records_repetition_stop(tmp_path: Path) -> None:
    items = load_fixture_items()
    scorers, _, _, _ = make_scorers()
    anchor = sine(220.0, 1.0, sample_rate=16000)
    context = dataclasses.replace(make_context(), repetition_stop=3)
    summary, _rows = run_evaluation(
        items,
        context=context,
        synthesizer_factory=FakeSynthesizer,
        scorers=scorers,
        audio_root=tmp_path / "audio",
        anchor=anchor,
    )
    assert summary.repetition_stop == 3
    restored = EvalSummary.model_validate_json(summary.model_dump_json())
    assert restored.repetition_stop == 3


def test_evaluate_language_records_and_isolates_repetition_audio(tmp_path: Path) -> None:
    audio_root = tmp_path / "audio"
    out = tmp_path / "pa.json"
    code = evaluate_language(
        lang="pa",
        systems="base,ft",
        asr="recorded",
        items=PA_ITEMS,
        out=out,
        engine="fake",
        recorded_asr=DEFAULT_RECORDED_ASR,
        audio_root=audio_root,
        repetition_stop="aligned80",
    )
    assert code == 0
    summary = EvalSummary.model_validate_json(out.read_text(encoding="utf-8"))
    assert summary.repetition_stop == "aligned80"
    assert (audio_root / "repetition-aligned80" / "pa" / "base").is_dir()
    assert not (audio_root / "pa").exists()

    default_root = tmp_path / "default-audio"
    default_out = tmp_path / "default.json"
    code = evaluate_language(
        lang="pa",
        systems="base",
        asr="recorded",
        items=PA_ITEMS,
        out=default_out,
        engine="fake",
        recorded_asr=DEFAULT_RECORDED_ASR,
        audio_root=default_root,
    )
    assert code == 0
    default_summary = EvalSummary.model_validate_json(default_out.read_text(encoding="utf-8"))
    assert default_summary.repetition_stop == DEFAULT_REPETITION_STOP
    cached = repetition_audio_root(default_root, DEFAULT_REPETITION_STOP)
    assert (cached / "pa" / "base").is_dir()


@pytest.mark.parametrize("asked", [2, 3, None])
def test_the_synthesizer_gets_the_rule_that_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, asked: int | None
) -> None:
    """Left out, the synthesizer would use its own default under another rule's name."""
    given: list[object] = []

    def factory(engine: str, **kwargs: object) -> object:
        del engine
        given.append(kwargs.get("repetition_stop"))
        return lambda: FakeSynthesizer()

    monkeypatch.setattr(eval_cli, "build_synthesizer_factory", factory)
    out = tmp_path / "pa.json"
    code = evaluate_language(
        lang="pa",
        systems="base",
        asr="recorded",
        items=PA_ITEMS,
        out=out,
        engine="fake",
        recorded_asr=DEFAULT_RECORDED_ASR,
        audio_root=tmp_path / "audio",
        repetition_stop=asked,
    )
    assert code == 0
    summary = EvalSummary.model_validate_json(out.read_text(encoding="utf-8"))
    assert given == [summary.repetition_stop] == [asked or DEFAULT_REPETITION_STOP]


def test_the_summary_names_the_decoder_that_made_the_clips(tmp_path: Path) -> None:
    items = load_fixture_items()[:2]

    def decoder(name: str | None, folder: str, count: int = 2) -> str | None:
        synthesizer = FakeSynthesizer()
        if name is not None:
            synthesizer.decoder = name  # type: ignore[attr-defined]
        summary, _rows = run_evaluation(
            items[:count],
            context=make_context(),
            synthesizer_factory=lambda: synthesizer,
            scorers=make_scorers()[0],
            systems=("base", "ft"),
            audio_root=tmp_path / folder,
            anchor=sine(220.0, 1.0, sample_rate=16000),
        )
        return summary.decoder

    assert decoder("mlx", "a", count=1) == "mlx"
    # Finished clips keep the decoder that made them, whatever scores them later.
    assert decoder("torch", "a", count=1) == "mlx"
    assert decoder("torch", "a") == "mixed"
    # Clips from before the note, or a synthesizer that doesn't say.
    assert decoder(None, "b") is None
    assert decoder("mlx", "b") is None


def test_eval_cli_repetition_stop_option_and_validation(tmp_path: Path) -> None:
    out = tmp_path / "pa.json"
    result = runner.invoke(
        eval_app,
        [
            "--lang",
            "pa",
            "--systems",
            "base",
            "--engine",
            "fake",
            "--asr",
            "recorded",
            "--items",
            str(PA_ITEMS),
            "--out",
            str(out),
            "--audio-root",
            str(tmp_path / "audio"),
            "--repetition-stop",
            "3",
        ],
    )
    assert result.exit_code == 0, result.output
    summary = EvalSummary.model_validate_json(out.read_text(encoding="utf-8"))
    assert summary.repetition_stop == 3

    bad = runner.invoke(
        eval_app,
        ["--lang", "pa", "--systems", "base", "--engine", "fake", "--repetition-stop", "bad"],
    )
    assert bad.exit_code == 2
    assert "repetition_stop" in bad.output


def test_a_clip_that_was_cut_off_is_not_taken_for_finished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from polyglot_tts.eval import runner as runner_module

    def interrupted(audio: Audio, path: Path) -> None:
        save_wav(audio, path)
        path.write_bytes(path.read_bytes()[:100])
        raise KeyboardInterrupt

    items = load_fixture_items()[:1]
    monkeypatch.setattr(runner_module, "save_wav", interrupted)
    with pytest.raises(KeyboardInterrupt):
        runner_module.synthesize_systems(items, FakeSynthesizer(), audio_root=tmp_path)
    monkeypatch.setattr(runner_module, "save_wav", save_wav)
    written = runner_module.synthesize_systems(items, FakeSynthesizer(), audio_root=tmp_path)
    assert len(written) == 2
    assert sorted(tmp_path.rglob("*.wav")) == sorted(written)
