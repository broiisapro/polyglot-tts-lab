"""Audio loading, resampling and writing helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from polyglot_tts.types import Audio


def resample(audio: Audio, target_sr: int) -> Audio:
    """Resample float32 mono audio with `torchaudio.functional.resample`."""
    if target_sr <= 0:
        raise ValueError(f"target_sr must be positive, got {target_sr}")
    if target_sr == audio.sample_rate:
        return audio
    samples = np.ascontiguousarray(audio.samples, dtype=np.float32)
    resampled = torchaudio.functional.resample(
        torch.from_numpy(samples), audio.sample_rate, target_sr
    )
    return Audio(
        samples=resampled.detach().cpu().numpy().astype(np.float32),
        sample_rate=target_sr,
    )


def load_audio(path: str | Path, target_sr: int | None = None) -> Audio:
    """Read an audio file, mix channels down to mono, optionally resample."""
    data, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1).astype(np.float32)
    audio = Audio(samples=mono, sample_rate=int(sample_rate))
    if target_sr is not None and target_sr != sample_rate:
        return resample(audio, target_sr)
    return audio


def save_wav(audio: Audio, path: str | Path) -> None:
    """Write 16-bit PCM WAV."""
    sf.write(path, audio.samples, audio.sample_rate, subtype="PCM_16")


def _mp3_compression_level(kbps: int, sample_rate: int) -> float:
    """Map a target bitrate onto libsndfile's compression scale.

    Mirrors `mpeg_l3_encoder_set_quality` from libsndfile 1.2.2: in constant
    bitrate mode the level linearly interpolates the MPEG bitrate range for
    the sample rate. `bitrate_mode="CONSTANT"` is required, as libsndfile
    otherwise encodes variable bitrate.
    """
    if sample_rate >= 32000:
        lowest, highest = 32, 320
    elif sample_rate >= 16000:
        lowest, highest = 8, 160
    else:
        lowest, highest = 8, 64
    if not lowest <= kbps <= highest:
        raise ValueError(
            f"kbps must be between {lowest} and {highest} at {sample_rate} Hz, got {kbps}"
        )
    return (highest - kbps) / (highest - lowest)


def save_mp3(audio: Audio, path: str | Path, kbps: int = 64) -> None:
    """Write a constant-bitrate MP3 at `kbps`."""
    compression_level = _mp3_compression_level(kbps, audio.sample_rate)
    sf.write(
        path,
        audio.samples,
        audio.sample_rate,
        format="MP3",
        subtype="MPEG_LAYER_III",
        compression_level=compression_level,
        bitrate_mode="CONSTANT",
    )
