"""Tests for the scorer sample-rate contract; weights only under `-m model`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from polyglot_tts.errors import SampleRateError
from polyglot_tts.eval.speaker import (
    SCORER_SAMPLE_RATE,
    EcapaSimilarity,
    WavLMSimilarity,
    to_16k,
)
from polyglot_tts.eval.utmos import UtmosScorer
from polyglot_tts.types import Audio
from tests.fixtures.synth import sine

FIXTURE_RATE = 24000
TONE_HZ = 1000.0
TOLERANCE_HZ = 5.0


def peak_frequency(audio: Audio) -> float:
    spectrum = np.abs(np.fft.rfft(audio.samples))
    frequencies = np.fft.rfftfreq(len(audio.samples), 1.0 / audio.sample_rate)
    return float(frequencies[int(np.argmax(spectrum))])


class SpyScorer:
    """Records every input and enforces the 16 kHz contract like a real scorer."""

    def __init__(self) -> None:
        self.inputs: list[Audio] = []

    def _record(self, audio: Audio) -> None:
        if audio.sample_rate != SCORER_SAMPLE_RATE:
            raise SampleRateError(
                f"scorers expect {SCORER_SAMPLE_RATE} Hz audio, got {audio.sample_rate} Hz"
            )
        self.inputs.append(audio)

    def similarity(self, audio: Audio, anchor: Audio) -> float:
        self._record(audio)
        self._record(anchor)
        return 0.5

    def score(self, audio: Audio) -> float:
        self._record(audio)
        return 3.0


def route_to_scorers(audio: Audio) -> dict[str, SpyScorer]:
    """The runner's call path: resample once, then hit every scorer."""
    spies = {"sim_wavlm": SpyScorer(), "sim_ecapa": SpyScorer(), "utmos": SpyScorer()}
    prepared = to_16k(audio)
    spies["sim_wavlm"].similarity(prepared, prepared)
    spies["sim_ecapa"].similarity(prepared, prepared)
    spies["utmos"].score(prepared)
    return spies


def test_24k_input_resampled_to_16k() -> None:
    audio_24k = sine(TONE_HZ, 1.0, sample_rate=FIXTURE_RATE)
    assert audio_24k.sample_rate == FIXTURE_RATE

    spies = route_to_scorers(audio_24k)
    for name, spy in spies.items():
        assert spy.inputs, name
        for seen in spy.inputs:
            assert seen.sample_rate == SCORER_SAMPLE_RATE
            assert abs(peak_frequency(seen) - TONE_HZ) <= TOLERANCE_HZ

    with pytest.raises(SampleRateError):
        WavLMSimilarity().similarity(audio_24k, audio_24k)
    with pytest.raises(SampleRateError):
        EcapaSimilarity().similarity(audio_24k, audio_24k)
    with pytest.raises(SampleRateError):
        UtmosScorer().score(audio_24k)


def test_to_16k_leaves_16k_audio_untouched() -> None:
    audio_16k = sine(TONE_HZ, 0.5, sample_rate=SCORER_SAMPLE_RATE)
    assert to_16k(audio_16k) is audio_16k


def test_zero_embedding_is_rejected() -> None:
    from polyglot_tts.eval.speaker import cosine_similarity

    with pytest.raises(ValueError):
        cosine_similarity(np.zeros(4, dtype=np.float32), np.ones(4, dtype=np.float32))


@pytest.mark.model
def test_real_scorers_self_similarity_and_naturalness() -> None:
    from polyglot_tts.audio import load_audio

    clips = sorted(Path("tests/fixtures/fleurs_mini/pa/wav").glob("*.wav"))
    assert len(clips) >= 3
    first = load_audio(clips[0])
    second = load_audio(clips[1])
    assert first.sample_rate == SCORER_SAMPLE_RATE

    wavlm = WavLMSimilarity()
    self_sim = wavlm.similarity(first, first)
    other_sim = wavlm.similarity(first, second)
    print(f"SIM-WavLM self={self_sim:.4f} other={other_sim:.4f}")
    assert self_sim > 0.99
    assert other_sim < self_sim

    ecapa = EcapaSimilarity()
    self_sim_ecapa = ecapa.similarity(first, first)
    other_sim_ecapa = ecapa.similarity(first, second)
    print(f"SIM-ECAPA self={self_sim_ecapa:.4f} other={other_sim_ecapa:.4f}")
    assert self_sim_ecapa > 0.99
    assert other_sim_ecapa < self_sim_ecapa

    utmos = UtmosScorer()
    for clip in clips[:3]:
        score = utmos.score(load_audio(clip))
        print(f"UTMOS {clip.name}: {score:.3f}")
        assert np.isfinite(score)
        assert 0.0 < score < 5.5
