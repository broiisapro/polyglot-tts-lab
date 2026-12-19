"""Tests for the deterministic fake synthesizer."""

import numpy as np
import pytest

from polyglot_tts.config import LANGUAGES
from polyglot_tts.errors import UnknownVoiceError, UnsupportedLanguageError
from polyglot_tts.fakes import SAMPLES_PER_TOKEN, FakeSynthesizer
from polyglot_tts.types import StreamingSynthesizer, SynthRequest

TEXT = "ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਤੁਹਾਡਾ ਕੀ ਹਾਲ ਹੈ?"


def test_fake_synthesizer_satisfies_streaming_protocol() -> None:
    synthesizer: StreamingSynthesizer = FakeSynthesizer()
    assert synthesizer.sample_rate == 24000


def _request(**overrides: object) -> SynthRequest:
    values: dict[str, object] = {"text": TEXT, "language": "pa"}
    values.update(overrides)
    return SynthRequest(**values)  # type: ignore[arg-type]


def test_languages_voices_and_rate() -> None:
    synthesizer = FakeSynthesizer()
    assert synthesizer.languages() == list(LANGUAGES)
    assert synthesizer.voices() == ["default"]
    assert synthesizer.sample_rate == 24000


def test_synthesize_is_deterministic() -> None:
    first = FakeSynthesizer().synthesize(_request())
    second = FakeSynthesizer().synthesize(_request())
    assert np.array_equal(first.audio.samples, second.audio.samples)
    assert first.n_speech_tokens == second.n_speech_tokens


def test_different_seeds_produce_different_tones() -> None:
    synthesizer = FakeSynthesizer()
    first = synthesizer.synthesize(_request(seed=1337))
    second = synthesizer.synthesize(_request(seed=1338))
    assert not np.array_equal(first.audio.samples, second.audio.samples)


def test_duration_is_proportional_to_text_length() -> None:
    result = FakeSynthesizer().synthesize(_request())
    expected_tokens = sum(1 for char in TEXT if not char.isspace())
    assert result.n_speech_tokens == expected_tokens
    assert result.audio.sample_rate == 24000
    assert result.audio.duration_s == pytest.approx(expected_tokens / 25, rel=1e-6)


def test_unknown_voice_raises() -> None:
    synthesizer = FakeSynthesizer()
    with pytest.raises(UnknownVoiceError):
        synthesizer.synthesize(_request(voice_id="not-a-voice"))
    with pytest.raises(UnknownVoiceError):
        next(synthesizer.stream(_request(voice_id="not-a-voice")))


def test_unknown_language_raises() -> None:
    synthesizer = FakeSynthesizer()
    with pytest.raises(UnsupportedLanguageError):
        synthesizer.synthesize(_request(language="xx"))
    with pytest.raises(UnsupportedLanguageError):
        next(synthesizer.stream(_request(language="xx")))


def test_stream_concatenation_matches_synthesize_exactly() -> None:
    synthesizer = FakeSynthesizer()
    request = _request()
    chunks = list(synthesizer.stream(request))
    offline = synthesizer.synthesize(request).audio.samples
    assert np.array_equal(np.concatenate(chunks), offline)


def test_stream_chunk_sizes_follow_token_counts() -> None:
    synthesizer = FakeSynthesizer()
    request = SynthRequest(text="a" * 120, language="ro")
    chunks = list(synthesizer.stream(request, first_chunk_tokens=25, chunk_tokens=50))
    sizes = [len(chunk) // SAMPLES_PER_TOKEN for chunk in chunks]
    assert sizes == [25, 50, 45]


def test_stream_honours_custom_chunk_sizes() -> None:
    synthesizer = FakeSynthesizer()
    request = SynthRequest(text="b" * 35, language="ro")
    chunks = list(synthesizer.stream(request, first_chunk_tokens=10, chunk_tokens=20))
    sizes = [len(chunk) // SAMPLES_PER_TOKEN for chunk in chunks]
    assert sizes == [10, 20, 5]


def test_stream_rejects_non_positive_chunk_sizes() -> None:
    synthesizer = FakeSynthesizer()
    with pytest.raises(ValueError):
        next(synthesizer.stream(_request(), first_chunk_tokens=0))
    with pytest.raises(ValueError):
        next(synthesizer.stream(_request(), chunk_tokens=0))


def test_recording_appends_every_request() -> None:
    synthesizer = FakeSynthesizer(record=True)
    first = _request()
    second = _request(text="bye", language="ro")
    synthesizer.synthesize(first)
    list(synthesizer.stream(second))
    assert synthesizer.requests == [first, second]


def test_recording_is_off_by_default() -> None:
    synthesizer = FakeSynthesizer()
    synthesizer.synthesize(_request())
    assert synthesizer.requests == []


def test_token_delay_applies_to_each_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    synthesizer = FakeSynthesizer(token_delay_s=0.002)
    calls: list[int] = []

    def fake_sleep(n_tokens: int) -> None:
        calls.append(n_tokens)

    monkeypatch.setattr(synthesizer, "_sleep_for_tokens", fake_sleep)
    request = SynthRequest(text="c" * 120, language="ro")
    chunks = list(synthesizer.stream(request, first_chunk_tokens=25, chunk_tokens=50))
    sizes = [len(chunk) // SAMPLES_PER_TOKEN for chunk in chunks]
    assert sizes == [25, 50, 45]
    assert calls == [25, 50, 45]
