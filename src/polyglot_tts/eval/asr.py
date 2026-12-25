"""ASR backends used by the evaluation harness.

Every backend forces the language: auto-detection silently transcribes Urdu as
Hindi and Ukrainian as Russian, which corrupts CER. Inputs must be 16 kHz mono
audio. The Whisper backends use the standard temperature fallback and
log-probability/no-speech thresholds so near-silent outputs produce empty
transcripts rather than hallucinated text while the language stays forced.
Whether a transcript is a loop that needs another attempt is decided here, by
`is_repetitive`, instead of by the libraries' compression ratio per byte: that
one rejects correct Tamil, which takes three bytes a letter. The `recorded`
backend reads committed fixture sets and never loads a model, so the default
test run stays offline.
"""

from __future__ import annotations

import gc
import importlib
import zlib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from pydantic import BaseModel

from polyglot_tts.config import (
    DEFAULT_WHISPER_REPO,
    DEFAULT_WHISPER_REVISION,
    AsrSettings,
)
from polyglot_tts.errors import SampleRateError
from polyglot_tts.reading import read_json
from polyglot_tts.schemas import AsrInfo, AsrRetryInfo
from polyglot_tts.types import Audio

ASR_SAMPLE_RATE = 16000
DEFAULT_RECORDED_ASR_DIR = Path("tests/fixtures/recorded_asr")
WHISPER_TEMPERATURES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
WHISPER_LOGPROB_THRESHOLD = -1.0
WHISPER_NO_SPEECH_THRESHOLD = 0.6
WHISPER_RETRY_SEED = 1337
# The decoder has 448 places and three go to the start, the language and the task.
# Both libraries stop after 224 by themselves, which is only about 100 characters
# of Punjabi or Bengali. Only the mlx backend is told otherwise so far.
WHISPER_MAX_TOKENS = 445
# Both limits were set on the FLEURS and Common Voice sentences of all eight
# languages; docs/eval-rigour.md has the numbers.
MAX_CHAR_COMPRESSION = 1.8
MAX_PHRASE_REPEATS = 3.0
MIN_LOOP_CHARS = 12
# What `_library_score` returns for a loop is above this, anything else below.
_LIBRARY_THRESHOLD = 0.5


def char_compression(text: str) -> float:
    """How much `text` compresses when every character counts as one byte."""
    if not text:
        return 0.0
    codes: dict[str, int] = {}
    data = bytes(codes.setdefault(character, len(codes)) % 256 for character in text)
    return len(data) / len(zlib.compress(data))


def phrase_repeats(text: str) -> float:
    """How often the most repeated phrase occurs directly after itself.

    Only stretches of at least `MIN_LOOP_CHARS` with a letter in them count, so
    a row of dots or "ha ha ha" is not a loop.
    """
    best = 1.0
    for period in range(1, len(text) // 2 + 1):
        matched = 0
        for index in range(len(text) - period):
            if text[index] != text[index + period]:
                matched = 0
                continue
            matched += 1
            span = matched + period
            if span >= MIN_LOOP_CHARS and span / period > best:
                phrase = text[index + 1 : index + 1 + period]
                if any(character.isalpha() for character in phrase):
                    best = span / period
    return best


def is_repetitive(text: str) -> bool:
    """Whether a transcript is a loop, by one rule for every script.

    The compression finds loops with small changes in them; the count finds a
    short loop at the end of an otherwise correct sentence.
    """
    text = text.strip()
    return char_compression(text) > MAX_CHAR_COMPRESSION or (
        phrase_repeats(text) >= MAX_PHRASE_REPEATS
    )


def whisper_retry_settings() -> AsrRetryInfo:
    """Everything that decides when Whisper tries again, for the result files."""
    return AsrRetryInfo(
        rule="characters",
        max_char_compression=MAX_CHAR_COMPRESSION,
        max_phrase_repeats=MAX_PHRASE_REPEATS,
        logprob_threshold=WHISPER_LOGPROB_THRESHOLD,
        no_speech_threshold=WHISPER_NO_SPEECH_THRESHOLD,
        temperatures=WHISPER_TEMPERATURES,
        seed=WHISPER_RETRY_SEED,
    )


def _library_score(text: str) -> float:
    return 1.0 if is_repetitive(text) else 0.0


@contextmanager
def replaced(module_name: str, **names: Any) -> Iterator[None]:
    """Replace functions of a library module, and put them back afterwards."""
    module = importlib.import_module(module_name)
    # A library that no longer has the function must fail here, not be ignored.
    before = {name: getattr(module, name) for name in names}
    try:
        for name, value in names.items():
            setattr(module, name, value)
        yield
    finally:
        for name, value in before.items():
            setattr(module, name, value)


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
        mx: Any = importlib.import_module("mlx.core")
        import mlx_whisper

        def draw(logits: Any, temperature: float) -> Any:
            # The library compiles this function, which freezes the random key:
            # every token then gets the same draw, whatever the seed.
            return mx.random.categorical(logits / temperature)

        mx.random.seed(WHISPER_RETRY_SEED)
        with replaced("mlx_whisper.decoding", compression_ratio=_library_score, categorical=draw):
            result = mlx_whisper.transcribe(
                np.ascontiguousarray(audio.samples, dtype=np.float32),
                path_or_hf_repo=self._resolve_model_path(),
                language=forced,
                task="transcribe",
                temperature=WHISPER_TEMPERATURES,
                compression_ratio_threshold=_LIBRARY_THRESHOLD,
                logprob_threshold=WHISPER_LOGPROB_THRESHOLD,
                no_speech_threshold=WHISPER_NO_SPEECH_THRESHOLD,
                condition_on_previous_text=False,
                sample_len=WHISPER_MAX_TOKENS,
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
        self._sampled = False

    def _ensure_model(self) -> Any:
        """The loaded model, new if the last clip used up random numbers.

        CTranslate2 reads its seed only when a model's threads start. Loading
        again after a retry gives every clip the same draws, whichever clips
        came before it and wherever an interrupted run carries on.
        """
        if self._sampled:
            self._model = None
            self._sampled = False
            # The model refers to itself, so only the collector frees its memory.
            gc.collect()
        if self._model is None:
            from faster_whisper import WhisperModel

            importlib.import_module("ctranslate2").set_random_seed(WHISPER_RETRY_SEED)
            model = WhisperModel(
                self.model,
                device=self.device,
                compute_type=self.compute_type,
                revision=None if self.revision == "n/a" else self.revision,
            )
            decode = model.generate_with_fallback

            def noting_retries(*args: Any, **kwargs: Any) -> Any:
                result = decode(*args, **kwargs)
                if result[2] > 0.0:  # the temperature of the last attempt
                    self._sampled = True
                return result

            model.generate_with_fallback = noting_retries
            self._model = model
        return self._model

    def transcribe(self, audio: Audio, language: str | None, *, key: str | None = None) -> str:
        require_16k(audio)
        forced = require_forced_language(language)
        model = self._ensure_model()
        with replaced("faster_whisper.transcribe", get_compression_ratio=_library_score):
            segments, _info = model.transcribe(
                np.ascontiguousarray(audio.samples, dtype=np.float32),
                language=forced,
                task="transcribe",
                beam_size=5,
                temperature=WHISPER_TEMPERATURES,
                compression_ratio_threshold=_LIBRARY_THRESHOLD,
                log_prob_threshold=WHISPER_LOGPROB_THRESHOLD,
                no_speech_threshold=WHISPER_NO_SPEECH_THRESHOLD,
                condition_on_previous_text=False,
            )
            # The segments are decoded while they're read, so read them in here.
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


class _RecordedTranscript(BaseModel):
    language: str | None = None
    text: str


class _RecordedSet(BaseModel):
    backend: str = ""
    model: str = "synthetic"
    entries: dict[str, _RecordedTranscript] = {}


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
                recorded = read_json(file, _RecordedSet)
                if recorded.backend != "recorded":
                    raise ValueError(f"{file} is not a recorded ASR set")
                models.add(recorded.model)
                for key, entry in recorded.entries.items():
                    if key in self._entries:
                        raise ValueError(f"duplicate recorded transcript key {key!r}")
                    self._entries[key] = (entry.language, entry.text)
        if not self._entries:
            raise ValueError(
                f"no recorded transcripts found in {', '.join(str(path) for path in paths)}"
            )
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
    raise ValueError(
        f"unknown ASR backend {name!r}; "
        "expected mlx, faster-whisper, faster-whisper-cuda or recorded"
    )


def _max_tokens(backend: str) -> int | None:
    """The token limit to record; None is the library's own."""
    return WHISPER_MAX_TOKENS if backend == MlxWhisperBackend.name else None


def scored_like_now(info: AsrInfo, backend: str) -> bool:
    """Whether a summary's recogniser is `backend` with today's settings."""
    if info.backend != backend:
        return False
    if backend == RecordedAsrBackend.name:
        return True
    return info.retry == whisper_retry_settings() and info.max_tokens == _max_tokens(backend)


def asr_info(backend: AsrBackend, language_forced: str) -> AsrInfo:
    """What an evaluation summary says about its recogniser."""
    retries = isinstance(backend, (MlxWhisperBackend, FasterWhisperBackend))
    return AsrInfo(
        backend=backend.name,
        model=backend.model,
        revision=backend.revision,
        language_forced=language_forced,
        retry=whisper_retry_settings() if retries else None,
        max_tokens=_max_tokens(backend.name),
    )
