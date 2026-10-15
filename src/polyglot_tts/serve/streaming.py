"""Wire-format conversions for streamed audio.

The model produces float32 in [-1, 1]; the wire carries little-endian
int16 PCM (D-43). Both directions live here so the server, the `say`
client and the benchmark use exactly the same mapping.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from polyglot_tts.types import FloatArray

PCM16_SCALE = 32767.0


def float32_to_pcm16le(chunk: FloatArray) -> bytes:
    """Clip, scale and encode one float32 chunk as little-endian int16."""
    clipped = np.clip(chunk, -1.0, 1.0)
    scaled: np.ndarray[Any, np.dtype[np.float64]] = np.rint(
        clipped.astype(np.float64) * PCM16_SCALE
    )
    samples: np.ndarray[Any, np.dtype[np.int16]] = scaled.astype("<i2")
    return samples.tobytes()


def pcm16le_to_float32(payload: bytes) -> FloatArray:
    """Decode little-endian int16 bytes back to float32 in [-1, 1]."""
    samples = np.frombuffer(payload, dtype="<i2").astype(np.float32)
    scaled: FloatArray = (samples / np.float32(PCM16_SCALE)).astype(np.float32)
    return scaled
