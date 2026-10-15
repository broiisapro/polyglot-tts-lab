"""Speaker-similarity scorers (SIM-WavLM primary, SIM-ECAPA secondary).

Both scorers consume 16 kHz mono `Audio` and raise `SampleRateError` on
anything else; callers resample 24 kHz model output with `to_16k` first.
Models load lazily on the first similarity call so constructing a scorer is
free and the default test run never touches weights.
"""

from __future__ import annotations

from typing import Any, Protocol, cast

import numpy as np
import numpy.typing as npt

from polyglot_tts.audio import resample
from polyglot_tts.config import (
    DEFAULT_ECAPA_REPO,
    DEFAULT_ECAPA_REVISION,
    DEFAULT_WAVLM_REPO,
    DEFAULT_WAVLM_REVISION,
)
from polyglot_tts.errors import SampleRateError
from polyglot_tts.types import Audio

SCORER_SAMPLE_RATE = 16000

FloatVector = npt.NDArray[np.float32]


def to_16k(audio: Audio) -> Audio:
    """Resample to the 16 kHz every scorer expects."""
    return resample(audio, SCORER_SAMPLE_RATE)


def require_16k(audio: Audio) -> Audio:
    """Raise `SampleRateError` unless the audio is already at 16 kHz."""
    if audio.sample_rate != SCORER_SAMPLE_RATE:
        raise SampleRateError(
            f"scorers expect {SCORER_SAMPLE_RATE} Hz audio, got {audio.sample_rate} Hz"
        )
    return audio


def cosine_similarity(a: FloatVector, b: FloatVector) -> float:
    """Cosine similarity between two embedding vectors."""
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0.0:
        raise ValueError("cannot compare zero embeddings")
    return float(np.dot(a, b) / denominator)


class SpeakerScorer(Protocol):
    """Cosine similarity between an output and the voice's anchor clip."""

    def similarity(self, audio: Audio, anchor: Audio) -> float: ...


class WavLMSimilarity:
    """`microsoft/wavlm-base-plus-sv` speaker-verification embeddings."""

    name = "sim_wavlm"

    def __init__(
        self,
        model_id: str = DEFAULT_WAVLM_REPO,
        revision: str = DEFAULT_WAVLM_REVISION,
        *,
        device: str = "cpu",
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.device = device
        self._model: Any = None
        self._extractor: Any = None

    def _ensure_model(self) -> tuple[Any, Any]:
        if self._model is None:
            from transformers import AutoFeatureExtractor, WavLMForXVector

            extractor: Any = cast(Any, AutoFeatureExtractor).from_pretrained(
                self.model_id, revision=self.revision
            )
            model: Any = cast(Any, WavLMForXVector).from_pretrained(
                self.model_id, revision=self.revision
            )
            model.to(self.device).eval()
            self._model = model
            self._extractor = extractor
        return self._model, self._extractor

    def _embedding(self, audio: Audio) -> FloatVector:
        require_16k(audio)
        import torch

        model, extractor = self._ensure_model()
        inputs = extractor(audio.samples, sampling_rate=SCORER_SAMPLE_RATE, return_tensors="pt")
        moved = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.no_grad():
            embeddings = model(**moved).embeddings
        embedding: FloatVector = embeddings.squeeze(0).detach().cpu().numpy().astype(np.float32)
        return embedding

    def similarity(self, audio: Audio, anchor: Audio) -> float:
        return cosine_similarity(self._embedding(audio), self._embedding(anchor))


class EcapaSimilarity:
    """SpeechBrain ECAPA-VoxCeleb speaker embeddings."""

    name = "sim_ecapa"

    def __init__(
        self,
        model_id: str = DEFAULT_ECAPA_REPO,
        revision: str = DEFAULT_ECAPA_REVISION,
        *,
        device: str = "cpu",
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.device = device
        self._model: Any = None

    def _ensure_model(self) -> Any:
        if self._model is None:
            from huggingface_hub import snapshot_download
            from speechbrain.inference.speaker import EncoderClassifier

            local_path = snapshot_download(self.model_id, revision=self.revision)
            self._model = EncoderClassifier.from_hparams(
                source=local_path,
                hparams_file="hyperparams.yaml",
                run_opts={"device": self.device},
            )
        return self._model

    def _embedding(self, audio: Audio) -> FloatVector:
        require_16k(audio)
        import torch

        classifier = self._ensure_model()
        wav = np.ascontiguousarray(audio.samples, dtype=np.float32)
        with torch.no_grad():
            embeddings = classifier.encode_batch(torch.from_numpy(wav))
        embedding: FloatVector = embeddings.squeeze().detach().cpu().numpy().astype(np.float32)
        return embedding

    def similarity(self, audio: Audio, anchor: Audio) -> float:
        return cosine_similarity(self._embedding(audio), self._embedding(anchor))
