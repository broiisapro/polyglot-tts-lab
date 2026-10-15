"""Deterministic synthetic audio generators used across the test suite.

Every generator returns a `polyglot_tts.types.Audio` (float32 mono). Sinusoids
and sweeps are deterministic by construction; noise takes a seed.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from polyglot_tts.types import Audio

DEFAULT_SAMPLE_RATE = 16000


def _time_axis(duration_s: float, sample_rate: int) -> npt.NDArray[np.float64]:
    if duration_s <= 0:
        raise ValueError(f"duration_s must be positive, got {duration_s}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    n_samples = round(duration_s * sample_rate)
    return np.arange(n_samples, dtype=np.float64) / sample_rate


def sine(
    frequency_hz: float,
    duration_s: float,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    amplitude: float = 0.5,
    phase: float = 0.0,
) -> Audio:
    """A single sine tone."""
    if frequency_hz <= 0:
        raise ValueError(f"frequency_hz must be positive, got {frequency_hz}")
    t = _time_axis(duration_s, sample_rate)
    samples = amplitude * np.sin(2.0 * np.pi * frequency_hz * t + phase)
    return Audio(samples=samples.astype(np.float32), sample_rate=sample_rate)


def sweep(
    start_hz: float,
    end_hz: float,
    duration_s: float,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    amplitude: float = 0.5,
) -> Audio:
    """A linear frequency sweep from `start_hz` to `end_hz`."""
    if start_hz <= 0 or end_hz <= 0:
        raise ValueError("sweep frequencies must be positive")
    t = _time_axis(duration_s, sample_rate)
    slope = (end_hz - start_hz) / duration_s
    phase = 2.0 * np.pi * (start_hz * t + 0.5 * slope * t**2)
    samples = amplitude * np.sin(phase)
    return Audio(samples=samples.astype(np.float32), sample_rate=sample_rate)


def noise(
    duration_s: float,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    seed: int = 1337,
    amplitude: float = 0.5,
) -> Audio:
    """Uniform white noise, deterministic for a given seed."""
    t = _time_axis(duration_s, sample_rate)
    rng = np.random.default_rng(seed)
    samples = amplitude * rng.uniform(-1.0, 1.0, size=t.shape)
    return Audio(samples=samples.astype(np.float32), sample_rate=sample_rate)


def silence(duration_s: float, sample_rate: int = DEFAULT_SAMPLE_RATE) -> Audio:
    """Digital silence of a given duration."""
    t = _time_axis(duration_s, sample_rate)
    return Audio(samples=np.zeros(t.shape, dtype=np.float32), sample_rate=sample_rate)
