"""Tests for the audio helpers."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from polyglot_tts.audio import load_audio, resample, save_mp3, save_wav
from polyglot_tts.types import Audio, FloatArray


def _sine(freq_hz: float, seconds: float, sample_rate: int, amplitude: float = 0.5) -> Audio:
    n_samples = int(seconds * sample_rate)
    time_axis = np.arange(n_samples, dtype=np.float32) / np.float32(sample_rate)
    samples = np.float32(amplitude) * np.sin(
        np.float32(2.0 * np.pi) * np.float32(freq_hz) * time_axis
    )
    return Audio(samples=samples.astype(np.float32), sample_rate=sample_rate)


def _peak_hz(samples: FloatArray, sample_rate: int) -> float:
    spectrum = np.abs(np.fft.rfft(samples))
    frequencies = np.fft.rfftfreq(len(samples), 1 / sample_rate)
    return float(frequencies[int(np.argmax(spectrum))])


def test_wav_round_trip_preserves_length_rate_and_tone(tmp_path: Path) -> None:
    audio = _sine(1000.0, 0.5, 24000)
    path = tmp_path / "tone.wav"
    save_wav(audio, path)

    loaded = load_audio(path)
    assert loaded.sample_rate == 24000
    assert loaded.samples.dtype == np.float32
    assert abs(len(loaded.samples) - len(audio.samples)) <= 1
    assert abs(_peak_hz(loaded.samples, 24000) - 1000.0) <= 5.0


def test_resample_24k_to_16k_preserves_tone() -> None:
    audio = _sine(440.0, 0.5, 24000)
    resampled = resample(audio, 16000)
    assert resampled.sample_rate == 16000
    assert len(resampled.samples) == 8000
    assert resampled.samples.dtype == np.float32
    assert abs(_peak_hz(resampled.samples, 16000) - 440.0) <= 5.0


def test_resample_to_the_same_rate_is_a_no_op() -> None:
    audio = _sine(440.0, 0.1, 24000)
    assert resample(audio, 24000) is audio


def test_resample_rejects_non_positive_rate() -> None:
    with pytest.raises(ValueError):
        resample(_sine(440.0, 0.1, 24000), 0)


def test_load_audio_mixes_stereo_to_mono(tmp_path: Path) -> None:
    left = _sine(440.0, 0.5, 16000, amplitude=0.5).samples
    right = np.zeros_like(left)
    path = tmp_path / "stereo.wav"
    sf.write(path, np.stack([left, right], axis=1), 16000, subtype="PCM_16")

    loaded = load_audio(path)
    assert loaded.samples.ndim == 1
    assert abs(_peak_hz(loaded.samples, 16000) - 440.0) <= 5.0
    assert np.max(np.abs(loaded.samples)) < 0.4


def test_load_audio_resamples_when_target_rate_is_given(tmp_path: Path) -> None:
    audio = _sine(440.0, 0.5, 24000)
    path = tmp_path / "tone.wav"
    save_wav(audio, path)

    loaded = load_audio(path, target_sr=16000)
    assert loaded.sample_rate == 16000
    assert len(loaded.samples) == 8000


def test_mp3_round_trip_at_64_kbps(tmp_path: Path) -> None:
    audio = _sine(440.0, 2.0, 24000)
    path = tmp_path / "tone.mp3"
    save_mp3(audio, path, kbps=64)

    size = path.stat().st_size
    assert 14000 < size < 19000
    loaded = load_audio(path)
    assert loaded.sample_rate == 24000
    assert abs(loaded.duration_s - 2.0) < 0.2


def test_mp3_rejects_out_of_range_bitrate(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        save_mp3(_sine(440.0, 0.1, 24000), tmp_path / "bad.mp3", kbps=5000)
