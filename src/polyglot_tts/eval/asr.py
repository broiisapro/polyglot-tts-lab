"""ASR backends used by the evaluation harness.

Every backend forces the language: auto-detection silently transcribes Urdu as
Hindi and Ukrainian as Russian, which corrupts CER. Inputs must be 16 kHz mono
audio. The Whisper backends use the standard temperature fallback and
compression-ratio/log-probability/no-speech thresholds so near-silent outputs
produce empty transcripts rather than hallucinated text while the language
stays forced. The `recorded` backend reads committed fixture sets and never
loads a model, so the default test run stays offline.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from polyglot_tts.config import (
    DEFAULT_WHISPER_REPO,
    DEFAULT_WHISPER_REVISION,
    AsrSettings,
)
from polyglot_tts.errors import SampleRateError
from polyglot_tts.types import Audio

ASR_SAMPLE_RATE = 16000
DEFAULT_RECORDED_ASR_DIR = Path("tests/fixtures/recorded_asr")
WHISPER_TEMPERATURES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
WHISPER_COMPRESSION_RATIO_THRESHOLD = 2.4
WHISPER_LOGPROB_THRESHOLD = -1.0
WHISPER_NO_SPEECH_THRESHOLD = 0.6


def require_16k(audio: Audio) -> Audio:
    """Raise `SampleRateError` unless the audio is already at 16 kHz."""
    if audio.sample_rate != ASR_SAMPLE_RATE:
        raise SampleRateError(f"ASR expects {ASR_SAMPLE_RATE} Hz audio, got {audio.sample_rate} Hz")
    return audio


def require_forced_language(language: str | None) -> str:
    """Return the forced language or raise if the caller left it unset."""
    if language is None:
        raise ValueError("ASR language must be forced; auto-detection is never allowed")
    return language


class AsrBackend(Protocol):
    """Transcribe 16 kHz `Audio` with an explicitly forced language."""

    name: str
    model: str
    revision: str

    def transcribe(self, audio: Audio, language: str | None, *, key: str | None = None) -> str:
        """Return the transcript; `key` names a fixture entry for `recorded`."""
        ...


class MlxWhisperBackend:
    """Whisper large-v3 through `mlx-whisper` on the Apple GPU."""

    name = "mlx"

    def __init__(
        self,
        model: str = DEFAULT_WHISPER_REPO,
        revision: str = DEFAULT_WHISPER_REVISION,
        *,
        model_path: str | Path | None = None,
    ) -> None:
        self.model = model
        self.revision = revision
        self._model_path = Path(model_path) if model_path is not None else None

    def _resolve_model_path(self) -> str:
        if self._model_path is None:
            from huggingface_hub import snapshot_download

            self._model_path = Path(snapshot_download(self.model, revision=self.revision))
        return str(self._model_path)

    def transcribe(self, audio: Audio, language: str | None, *, key: str | None = None) -> str:
        require_16k(audio)
        forced = require_forced_language(language)
        import mlx_whisper

        result = mlx_whisper.transcribe(
            np.ascontiguousarray(audio.samples, dtype=np.float32),
            path_or_hf_repo=self._resolve_model_path(),
            language=forced,
            task="transcribe",
            temperature=WHISPER_TEMPERATURES,
            compression_ratio_threshold=WHISPER_COMPRESSION_RATIO_THRESHOLD,
            logprob_threshold=WHISPER_LOGPROB_THRESHOLD,
            no_speech_threshold=WHISPER_NO_SPEECH_THRESHOLD,
            condition_on_previous_text=False,
            verbose=None,
        )
        return str(result["text"]).strip()


class FasterWhisperBackend:
    """Whisper large-v3 through `faster-whisper` (CPU int8 by default)."""

    name = "faster-whisper"

    def __init__(
        self,
        model: str = "large-v3",
        revision: str | None = None,
        *,
        device: str = "cpu",
        compute_type: str = "int8",
    ) -> None:
        self.model = model
        self.revision = revision if revision is not None else "n/a"
        self.device = device
        self.compute_type = compute_type
        self._model: Any = None

    def _ensure_model(self) -> Any:
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model,
                device=self.device,
                compute_type=self.compute_type,
                revision=None if self.revision == "n/a" else self.revision,
            )
        return self._model

    def transcribe(self, audio: Audio, language: str | None, *, key: str | None = None) -> str:
        require_16k(audio)
        forced = require_forced_language(language)
        model = self._ensure_model()
        segments, _info = model.transcribe(
            np.ascontiguousarray(audio.samples, dtype=np.float32),
            language=forced,
            task="transcribe",
            beam_size=5,
            temperature=WHISPER_TEMPERATURES,
            compression_ratio_threshold=WHISPER_COMPRESSION_RATIO_THRESHOLD,
            log_prob_threshold=WHISPER_LOGPROB_THRESHOLD,
            no_speech_threshold=WHISPER_NO_SPEECH_THRESHOLD,
            condition_on_previous_text=False,
        )
        return "".join(segment.text for segment in segments).strip()


class FasterWhisperCudaBackend(FasterWhisperBackend):
    """Whisper large-v3 on a CUDA GPU in float16 through `faster-whisper`."""

    name = "faster-whisper-cuda"

    def __init__(self, model: str = "large-v3", revision: str | None = None) -> None:
        super().__init__(model, revision, device="cuda", compute_type="float16")


def _fixture_files(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(path.glob("*.json"))
    if path.is_file():
        return [path]
    raise FileNotFoundError(f"no recorded ASR set at {path}")


class RecordedAsrBackend:
    """Look transcripts up in committed recorded fixture sets.

    A path may be one set file or a directory; a directory loads every `*.json`
    in sorted order and merges the sets (their keys must be disjoint).
    """

    name = "recorded"

    def __init__(self, paths: str | Path | Sequence[str | Path]) -> None:
        if isinstance(paths, (str, Path)):
            paths = [paths]
        self._entries: dict[str, tuple[str | None, str]] = {}
        models: set[str] = set()
        for raw_path in paths:
            for file in _fixture_files(Path(raw_path)):
                payload = json.loads(file.read_text(encoding="utf-8"))
                if payload.get("backend") != "recorded":
                    raise ValueError(f"{file} is not a recorded ASR set")
                models.add(str(payload.get("model", "synthetic")))
                for key, entry in payload["entries"].items():
                    if key in self._entries:
                        raise ValueError(f"duplicate recorded transcript key {key!r}")
                    self._entries[key] = (entry.get("language"), str(entry["text"]))
        if not self._entries:
            raise ValueError(f"no recorded transcripts found in {paths!r}")
        self.model = ", ".join(sorted(models))
        self.revision = "n/a"

    def transcribe(self, audio: Audio, language: str | None, *, key: str | None = None) -> str:
        require_16k(audio)
        forced = require_forced_language(language)
        if key is None:
            raise ValueError("the recorded backend needs a lookup key")
        if key not in self._entries:
            raise KeyError(f"no recorded transcript for key {key!r}")
        entry_language, text = self._entries[key]
        if entry_language is None:
            raise ValueError(f"recorded transcript {key!r} has no language")
        if entry_language != forced:
            raise ValueError(
                f"recorded transcript {key!r} was forced to {entry_language!r}, "
                f"but {forced!r} was requested"
            )
        return text


def build_asr_backend(
    name: str,
    settings: AsrSettings | None = None,
    *,
    recorded_path: str | Path | None = None,
) -> AsrBackend:
    """Build one of the three backends by name; `recorded` reads fixtures."""
    settings = settings if settings is not None else AsrSettings()
    if name == "mlx":
        return MlxWhisperBackend(settings.model, settings.revision)
    if name == "faster-whisper":
        return FasterWhisperBackend()
    if name == "faster-whisper-cuda":
        return FasterWhisperCudaBackend()
    if name == "recorded":
        return RecordedAsrBackend(
            recorded_path if recorded_path is not None else DEFAULT_RECORDED_ASR_DIR
        )
    raise ValueError(f"unknown ASR backend {name!r}")
