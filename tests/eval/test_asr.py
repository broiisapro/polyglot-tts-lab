"""Tests for the ASR backends; models only load under `-m model`."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from polyglot_tts.config import AsrSettings
from polyglot_tts.errors import SampleRateError
from polyglot_tts.eval.asr import (
    ASR_SAMPLE_RATE,
    DEFAULT_RECORDED_ASR_DIR,
    FasterWhisperBackend,
    MlxWhisperBackend,
    RecordedAsrBackend,
    build_asr_backend,
)
from polyglot_tts.types import Audio
from tests.fixtures.synth import sine

FIXTURES = Path("tests/fixtures/recorded_asr")
FAKE_SET = FIXTURES / "fake.json"
PA_SET = FIXTURES / "fleurs_mini_pa.json"

PA_UTT = "fleurs_pa_in_3599754193300304600"


@pytest.fixture
def audio_16k() -> Audio:
    return sine(1000.0, 0.5, sample_rate=16000)


@pytest.fixture
def audio_24k() -> Audio:
    return sine(1000.0, 0.5, sample_rate=24000)


class RecordingTranscribe:
    """Stands in for `mlx_whisper.transcribe` and records its kwargs."""

    def __init__(self) -> None:
        self.calls: list[tuple[object, dict[str, object]]] = []

    def __call__(self, audio: object, **kwargs: object) -> dict[str, str]:
        self.calls.append((audio, kwargs))
        return {"text": " transcript "}


def test_language_is_forced_not_autodetected(
    audio_16k: Audio, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded = RecordedAsrBackend([FAKE_SET, PA_SET])
    with pytest.raises(ValueError):
        recorded.transcribe(audio_16k, None, key=f"base/{PA_UTT}")

    # A stub injected into `sys.modules` so this test needs no mlx extra.
    spy = RecordingTranscribe()
    stub: Any = types.ModuleType("mlx_whisper")
    stub.transcribe = spy
    monkeypatch.setitem(sys.modules, "mlx_whisper", stub)
    mlx = MlxWhisperBackend(model_path="/nonexistent/model")
    transcript = mlx.transcribe(audio_16k, "ur")
    assert transcript == "transcript"
    assert spy.calls[0][1].get("language") == "ur"

    faster_calls: list[dict[str, object]] = []

    class FakeWhisperModel:
        def transcribe(self, audio: object, **kwargs: object) -> tuple[list[object], object]:
            faster_calls.append(kwargs)

            class Segment:
                text = " faster "

            return [Segment()], object()

    backend = FasterWhisperBackend()
    monkeypatch.setattr(backend, "_ensure_model", lambda: FakeWhisperModel())
    assert backend.transcribe(audio_16k, "ur").strip() == "faster"
    assert faster_calls[0]["language"] == "ur"


def test_backends_reject_non_16k_audio(audio_24k: Audio) -> None:
    recorded = RecordedAsrBackend(FAKE_SET)
    with pytest.raises(SampleRateError):
        recorded.transcribe(audio_24k, "pa", key=f"base/{PA_UTT}")
    with pytest.raises(SampleRateError):
        MlxWhisperBackend(model_path="/nonexistent/model").transcribe(audio_24k, "pa")
    with pytest.raises(SampleRateError):
        FasterWhisperBackend().transcribe(audio_24k, "pa")


def test_recorded_backend_merges_sets_and_looks_up_keys(audio_16k: Audio) -> None:
    backend = RecordedAsrBackend([FAKE_SET, PA_SET])
    assert backend.name == "recorded"
    assert backend.model == "mlx-community/whisper-large-v3-mlx, synthetic"
    assert backend.revision == "n/a"
    text = backend.transcribe(audio_16k, "pa", key=f"ft/{PA_UTT}")
    assert "ਚਾਲਕ" in text
    with pytest.raises(KeyError):
        backend.transcribe(audio_16k, "pa", key="ft/missing")
    with pytest.raises(ValueError):
        backend.transcribe(audio_16k, "ur", key=f"ft/{PA_UTT}")


def test_recorded_backend_requires_a_key_and_set(audio_16k: Audio) -> None:
    backend = RecordedAsrBackend(FAKE_SET)
    with pytest.raises(ValueError):
        backend.transcribe(audio_16k, "pa")
    with pytest.raises(FileNotFoundError):
        RecordedAsrBackend(Path("does/not/exist"))


def test_recorded_backend_entry_without_language_raises(audio_16k: Audio, tmp_path: Path) -> None:
    fixture = tmp_path / "set.json"
    fixture.write_text(
        json.dumps(
            {
                "backend": "recorded",
                "model": "synthetic",
                "language_forced": True,
                "entries": {"base/utt": {"language": None, "text": "x"}},
            }
        ),
        encoding="utf-8",
    )
    backend = RecordedAsrBackend(fixture)
    with pytest.raises(ValueError):
        backend.transcribe(audio_16k, "pa", key="base/utt")


def test_recorded_backend_rejects_duplicate_keys(audio_16k: Audio, tmp_path: Path) -> None:
    payload = {
        "backend": "recorded",
        "model": "synthetic",
        "language_forced": True,
        "entries": {"base/utt": {"language": "pa", "text": "x"}},
    }
    first = tmp_path / "a.json"
    second = tmp_path / "b.json"
    first.write_text(json.dumps(payload), encoding="utf-8")
    second.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        RecordedAsrBackend([first, second])


def test_build_asr_backend_selects_by_name(audio_16k: Audio) -> None:
    settings = AsrSettings()
    recorded = build_asr_backend("recorded", settings, recorded_path=FAKE_SET)
    assert isinstance(recorded, RecordedAsrBackend)
    mlx = build_asr_backend("mlx", settings)
    assert isinstance(mlx, MlxWhisperBackend)
    assert (mlx.model, mlx.revision) == (settings.model, settings.revision)
    faster = build_asr_backend("faster-whisper", settings)
    assert isinstance(faster, FasterWhisperBackend)
    with pytest.raises(ValueError):
        build_asr_backend("nope", settings)


def test_default_recorded_directory_covers_the_real_fixtures(audio_16k: Audio) -> None:
    assert DEFAULT_RECORDED_ASR_DIR.is_dir()
    backend = RecordedAsrBackend(DEFAULT_RECORDED_ASR_DIR)
    for key in (f"gt/{PA_UTT}", f"base/{PA_UTT}", f"ft/{PA_UTT}"):
        assert backend.transcribe(audio_16k, "pa", key=key)


@pytest.mark.model
def test_mlx_backend_transcribes_fixture_clips_with_forced_language() -> None:
    from polyglot_tts.audio import load_audio
    from polyglot_tts.eval.metrics import utterance_cer
    from polyglot_tts.text.normalize import normalize_for_eval

    items = [
        json.loads(line)
        for line in Path("tests/fixtures/fleurs_mini/pa/eval.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ][:3]
    backend = MlxWhisperBackend()
    for item in items:
        audio = load_audio(item["gt_audio_path"])
        assert audio.sample_rate == ASR_SAMPLE_RATE
        hypothesis = backend.transcribe(audio, "pa")
        cer = utterance_cer(item["text_norm"], normalize_for_eval(hypothesis, "pa"))
        print(f"{item['utt_id']}: CER={cer:.3f}")
        print(f"  ref: {item['text_norm']}")
        print(f"  hyp: {hypothesis}")
        assert cer < 1.0
