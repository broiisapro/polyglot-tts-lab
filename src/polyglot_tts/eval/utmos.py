"""UTMOS (`utmos22_strong`) naturalness scorer.

The predictor was trained on English speech, so every reported number is a
relative base-vs-fine-tuned proxy with that caveat attached, never an absolute
MOS. The model loads lazily on the first `score` call. Clips shorter than
`MIN_SCORER_S` are zero-padded at the end first, exactly like the speaker
scorers, so degenerate base-model outputs stay scorable.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
import torch

from polyglot_tts.eval.speaker import SCORER_SAMPLE_RATE, pad_for_scoring
from polyglot_tts.types import Audio

UTMOS_HUB_REPO = "tarepan/SpeechMOS:v1.2.0"
UTMOS_HUB_MODEL = "utmos22_strong"


class NaturalnessScorer(Protocol):
    """Scores the naturalness of 16 kHz mono audio."""

    name: str

    def score(self, audio: Audio) -> float: ...


class UtmosScorer:
    """`score(audio) -> float` for 16 kHz mono audio."""

    name = "utmos"

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self._model: Any = None

    def _ensure_model(self) -> Any:
        if self._model is None:
            hub: Any = torch.hub
            model: Any = hub.load(UTMOS_HUB_REPO, UTMOS_HUB_MODEL, trust_repo=True)
            self._model = model.to(self.device).eval()
        return self._model

    def score(self, audio: Audio) -> float:
        padded = pad_for_scoring(audio)
        model = self._ensure_model()
        wav = np.ascontiguousarray(padded.samples, dtype=np.float32)
        tensor = torch.from_numpy(wav).unsqueeze(0).to(self.device)
        with torch.no_grad():
            value = model(tensor, SCORER_SAMPLE_RATE)
        return float(value.reshape(-1)[0])
