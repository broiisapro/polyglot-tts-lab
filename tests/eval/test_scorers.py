"""Tests for the scorer sample-rate contract; weights only under `-m model`."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from polyglot_tts.audio import save_wav
from polyglot_tts.errors import SampleRateError
from polyglot_tts.eval.runner import ScorerSet, audio_path, score_systems
from polyglot_tts.eval.speaker import (
    MIN_SCORER_S,
    SCORER_SAMPLE_RATE,
    EcapaSimilarity,
    WavLMSimilarity,
    pad_for_scoring,
    to_16k,
)
from polyglot_tts.eval.utmos import UtmosScorer
from polyglot_tts.schemas import EvalItem
from polyglot_tts.text.normalize import normalize_for_eval
from polyglot_tts.types import Audio
from tests.fixtures.synth import sine

FIXTURE_RATE = 24000
TONE_HZ = 1000.0
TOLERANCE_HZ = 5.0
PAD_SAMPLES = int(MIN_SCORER_S * SCORER_SAMPLE_RATE)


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


class SpyAsr:
    name = "spy"
    model = "spy"
    revision = "n/a"

    def __init__(self) -> None:
        self.inputs: list[Audio] = []

    def transcribe(self, audio: Audio, language: str | None, *, key: str | None = None) -> str:
        assert language == "pa"
        assert key == "base/utt_1"
        if audio.sample_rate != SCORER_SAMPLE_RATE:
            raise SampleRateError(
                f"ASR expects {SCORER_SAMPLE_RATE} Hz audio, got {audio.sample_rate} Hz"
            )
        self.inputs.append(audio)
        return "test"


def test_24k_input_resampled_to_16k(tmp_path: Path) -> None:
    audio_root = tmp_path / "audio"
    path = audio_path(audio_root, "pa", "base", "utt_1")
    path.parent.mkdir(parents=True)
    save_wav(sine(TONE_HZ, 1.0, sample_rate=FIXTURE_RATE), path)
    item = EvalItem(
        utt_id="utt_1",
        lang="pa",
        fleurs_id=1,
        text="test",
        text_norm=normalize_for_eval("test", "pa"),
        gt_audio_path="",
        english=None,
    )
    asr = SpyAsr()
    spies = {
        "asr": asr,
        "sim_wavlm": SpyScorer(),
        "sim_ecapa": SpyScorer(),
        "utmos": SpyScorer(),
    }
    metrics, rows = score_systems(
        [item],
        ScorerSet(
            asr=asr,  # type: ignore[arg-type]
            sim_wavlm=spies["sim_wavlm"],  # type: ignore[arg-type]
            sim_ecapa=spies["sim_ecapa"],  # type: ignore[arg-type]
            utmos=spies["utmos"],  # type: ignore[arg-type]
        ),
        lang="pa",
        whisper_code="pa",
        systems=("base",),
        audio_root=audio_root,
        anchor=sine(TONE_HZ, 1.0, sample_rate=SCORER_SAMPLE_RATE),
    )
    assert "base" in metrics
    assert rows and rows[0].system == "base"
    for name, spy in spies.items():
        assert spy.inputs, name
        for seen in spy.inputs:
            assert seen.sample_rate == SCORER_SAMPLE_RATE
            assert abs(peak_frequency(seen) - TONE_HZ) <= TOLERANCE_HZ

    audio_24k = sine(TONE_HZ, 1.0, sample_rate=FIXTURE_RATE)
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


def test_pad_for_scoring_pads_at_the_end_and_keeps_content() -> None:
    short = sine(TONE_HZ, 0.25, sample_rate=SCORER_SAMPLE_RATE)
    padded = pad_for_scoring(short)

    assert padded.duration_s == pytest.approx(MIN_SCORER_S)
    assert len(padded.samples) == PAD_SAMPLES
    assert np.array_equal(padded.samples[: len(short.samples)], short.samples)
    assert np.all(padded.samples[len(short.samples) :] == 0.0)
    assert padded.sample_rate == SCORER_SAMPLE_RATE

    long = sine(TONE_HZ, 2.0, sample_rate=SCORER_SAMPLE_RATE)
    assert pad_for_scoring(long) is long

    empty = Audio(samples=np.zeros(0, dtype=np.float32), sample_rate=SCORER_SAMPLE_RATE)
    padded_empty = pad_for_scoring(empty)
    assert len(padded_empty.samples) == PAD_SAMPLES
    assert np.all(padded_empty.samples == 0.0)

    with pytest.raises(SampleRateError):
        pad_for_scoring(sine(TONE_HZ, 0.3, sample_rate=FIXTURE_RATE))


def clip_of(seconds: float) -> Audio:
    if seconds <= 0.0:
        return Audio(samples=np.zeros(0, dtype=np.float32), sample_rate=SCORER_SAMPLE_RATE)
    return sine(TONE_HZ, seconds, sample_rate=SCORER_SAMPLE_RATE)


class RecordingFeatureExtractor:
    """Stands in for `AutoFeatureExtractor`; records the sample count it sees."""

    def __init__(self, seen: list[int]) -> None:
        self.seen = seen

    def __call__(self, samples: Any, sampling_rate: int, return_tensors: str) -> dict[str, Any]:
        array = np.asarray(samples, dtype=np.float32)
        self.seen.append(len(array))
        return {"input_values": torch.from_numpy(array).unsqueeze(0)}


class FakeXVectorHead:
    def __call__(self, **inputs: Any) -> SimpleNamespace:
        return SimpleNamespace(embeddings=torch.tensor([[1.0, 0.0]]))


class RecordingEcapaClassifier:
    """Stands in for the SpeechBrain classifier; records the sample count."""

    def __init__(self, seen: list[int]) -> None:
        self.seen = seen

    def encode_batch(self, wav: Any) -> Any:
        self.seen.append(int(wav.shape[-1]))
        return torch.tensor([[[1.0, 0.0]]])


class RecordingUtmosModel:
    def __init__(self, seen: list[int]) -> None:
        self.seen = seen

    def __call__(self, tensor: Any, sample_rate: int) -> Any:
        self.seen.append(int(tensor.shape[-1]))
        return torch.tensor([3.0])


@pytest.mark.parametrize("kind", ["wavlm", "ecapa", "utmos"])
def test_short_and_empty_clips_are_padded_before_the_model(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """0.05 s, 0.3 s and empty clips reach every scorer at MIN_SCORER_S."""
    seen: list[int] = []
    anchor = sine(TONE_HZ, 2.0, sample_rate=SCORER_SAMPLE_RATE)

    def run(audio: Audio) -> float:
        if kind == "wavlm":
            return WavLMSimilarity().similarity(audio, anchor)
        if kind == "ecapa":
            return EcapaSimilarity().similarity(audio, anchor)
        return UtmosScorer().score(audio)

    if kind == "wavlm":
        monkeypatch.setattr(
            WavLMSimilarity,
            "_ensure_model",
            lambda self: (FakeXVectorHead(), RecordingFeatureExtractor(seen)),
        )
    elif kind == "ecapa":
        classifier = RecordingEcapaClassifier(seen)
        monkeypatch.setattr(EcapaSimilarity, "_ensure_model", lambda self: classifier)
    else:
        utmos_model = RecordingUtmosModel(seen)
        monkeypatch.setattr(UtmosScorer, "_ensure_model", lambda self: utmos_model)

    for seconds in (0.05, 0.3, 0.0):
        seen.clear()
        run(clip_of(seconds))
        assert seen, (kind, seconds)
        assert seen[0] == PAD_SAMPLES, (kind, seconds, seen)

    seen.clear()
    run(sine(TONE_HZ, 2.0, sample_rate=SCORER_SAMPLE_RATE))
    assert seen[0] == 2 * SCORER_SAMPLE_RATE, (kind, seen)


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
