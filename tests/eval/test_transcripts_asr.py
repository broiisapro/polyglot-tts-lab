"""Utterance transcripts and Whisper hallucination thresholds."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from polyglot_tts.eval.asr import FasterWhisperBackend, MlxWhisperBackend
from polyglot_tts.eval.runner import ScorerSet, run_evaluation, write_results
from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.types import Audio
from tests.eval.test_runner import make_context, make_items
from tests.fixtures.synth import sine


class RawTranscriptAsr:
    name = "raw"
    model = "raw"
    revision = "n/a"

    def transcribe(self, audio: Audio, language: str | None, *, key: str | None = None) -> str:
        assert language == "pa"
        assert audio.sample_rate == 16000
        return "Hello, World! Evaluation."


def test_utterance_rows_store_raw_and_normalised_hypotheses(tmp_path: Path) -> None:
    items = make_items(tmp_path, 1)
    summary, rows = run_evaluation(
        items,
        context=make_context(),
        synthesizer_factory=FakeSynthesizer,
        scorers=ScorerSet(asr=RawTranscriptAsr()),
        systems=("base",),
        audio_root=tmp_path / "audio",
    )
    assert len(rows) == 1
    row = rows[0]
    assert row.hypothesis_raw == "Hello, World! Evaluation."
    assert row.hypothesis_norm == "hello world evaluation"
    json_row = row.to_json()
    assert json_row["hypothesis_raw"] == "Hello, World! Evaluation."
    assert json_row["hypothesis_norm"] == "hello world evaluation"

    out = tmp_path / "pa.json"
    utts = tmp_path / "pa.utts.jsonl"
    write_results(summary, rows, out, utts)
    line = json.loads(utts.read_text(encoding="utf-8").splitlines()[0])
    assert line["hypothesis_raw"] == "Hello, World! Evaluation."
    assert line["hypothesis_norm"] == "hello world evaluation"
    assert "hypothesis_raw" not in json.loads(out.read_text(encoding="utf-8"))


def test_mlx_backend_uses_standard_hallucination_thresholds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def fake_transcribe(audio: object, **kwargs: object) -> dict[str, str]:
        calls.append(kwargs)
        return {"text": " transcript "}

    stub: types.ModuleType = types.ModuleType("mlx_whisper")
    stub.transcribe = fake_transcribe  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_whisper", stub)
    backend = MlxWhisperBackend(model_path="/nonexistent/model")
    text = backend.transcribe(sine(1000.0, 0.5, sample_rate=16000), "ur")
    assert text == "transcript"
    assert calls[0]["language"] == "ur"
    assert calls[0]["temperature"] == (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    assert calls[0]["compression_ratio_threshold"] == pytest.approx(2.4)
    assert calls[0]["logprob_threshold"] == pytest.approx(-1.0)
    assert calls[0]["no_speech_threshold"] == pytest.approx(0.6)


def test_faster_whisper_backend_uses_standard_hallucination_thresholds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    class FakeModel:
        def transcribe(self, audio: object, **kwargs: object) -> tuple[list[object], object]:
            calls.append(kwargs)
            return [], object()

    backend = FasterWhisperBackend()
    monkeypatch.setattr(backend, "_ensure_model", lambda: FakeModel())
    assert backend.transcribe(sine(1000.0, 0.5, sample_rate=16000), "ur") == ""
    assert calls[0]["language"] == "ur"
    assert calls[0]["temperature"] == (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    assert calls[0]["compression_ratio_threshold"] == pytest.approx(2.4)
    assert calls[0]["log_prob_threshold"] == pytest.approx(-1.0)
    assert calls[0]["no_speech_threshold"] == pytest.approx(0.6)
