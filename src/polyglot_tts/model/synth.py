"""The Chatterbox synthesizer: offline and streaming.

One loaded model serves both systems. `system="base"` uses the original
tokenizer with the proxy-language token, NFKD-normalised text and the adapters
disabled; `system="ft"` uses the extended tokenizer, the target language token
and that language's LoRA adapter and text rows. Both seed the sampler from
`SynthRequest.seed` and watermark every returned sample.

Before `assets/tokenizer/added_tokens.json` has been written the synthesizer
starts in base-only mode: the text rows are not resized or warm-started, and
`system="ft"` raises `UnsupportedLanguageError("no fine-tuned adapter for
<lang>")`. The same error is raised for a language whose adapter directory
does not exist.

Streaming behaviour: the first chunk is vocoded after `first_chunk_tokens`
speech tokens, later chunks every `chunk_tokens`, each with speech-token left
context and a 20 ms crossfade at the join. The iterator's `close()` stops the
producer at the next token boundary.
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch

from polyglot_tts.audio import load_audio, resample
from polyglot_tts.config import (
    LANGUAGES,
    DecoderChoice,
    LanguageConfig,
    ModelConfig,
    load_language_configs,
    load_model_config,
)
from polyglot_tts.errors import (
    NothingToSayError,
    TextTooLongError,
    UnknownVoiceError,
    UnsupportedLanguageError,
)
from polyglot_tts.model import decode, generate, lora, rows, tokenizer_ext, warmstart
from polyglot_tts.model import voices as voice_registry
from polyglot_tts.model.loader import ChatterboxV3, load_chatterbox
from polyglot_tts.model.repetition import (
    RepetitionStopRule,
    RepetitionStopValue,
    parse_repetition_stop,
)
from polyglot_tts.model.voices import ANCHOR_LANGUAGE, Voice
from polyglot_tts.text.normalize import has_words, normalize_source_text
from polyglot_tts.text.numbers import spell_out_numbers
from polyglot_tts.types import Audio, FloatArray, SynthRequest, SynthResult

if TYPE_CHECKING:
    from polyglot_tts.model.batch import ChatterboxBatchStream

SAMPLE_RATE = 24000
MAX_TEXT_CHARS = 400
MAX_SPOKEN_CHARS = 1000  # once numbers are written as words
LEFT_CONTEXT_TOKENS = 25
FADE_MS = 20
WATERMARK_SAMPLE_RATE = 24000
# Perth's STFT reflect-pads by n_fft / 2 at its 32 kHz working rate, so a
# buffer shorter than ~32 ms raises "Padding size should be less than the
# corresponding input dimension". A quarter second leaves a wide margin for
# that minimum and for any resampling around it.
WATERMARK_MIN_SECONDS = 0.25
WATERMARK_MIN_SAMPLES = int(SAMPLE_RATE * WATERMARK_MIN_SECONDS)
TOKEN_CACHE_SIZE = 256
MAX_PROMPT_SECONDS = 10

logger = logging.getLogger(__name__)


def _find_repo_file(relative: Path) -> Path:
    origin = Path(__file__).resolve()
    for parent in [origin, *list(origin.parents)]:
        candidate = parent / relative
        if candidate.exists():
            return candidate
    fallback = Path.cwd() / relative
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"could not find {relative}")


def _resolve_assets_dir(tokenizer_dir: str | Path) -> Path | None:
    """The tokenizer-extension directory, or None before it has been written.

    `added_tokens.json` is the extension's marker: when it is absent the
    synthesizer runs in base-only mode instead of failing.
    """
    path = Path(tokenizer_dir)
    if (path / tokenizer_ext.ADDED_TOKENS_FILE).is_file():
        return path
    try:
        found = _find_repo_file(path)
    except FileNotFoundError:
        return None
    return found if (found / tokenizer_ext.ADDED_TOKENS_FILE).is_file() else None


class StreamEmitter:
    """Turn decoded speech tokens into watermarked, crossfaded audio chunks."""

    def __init__(
        self,
        synth: ChatterboxSynth,
        gen_ref: dict[str, Any],
        first_chunk_tokens: int,
        chunk_tokens: int,
        seed: int = 0,
    ) -> None:
        if first_chunk_tokens <= 0 or chunk_tokens <= 0:
            raise ValueError("chunk token counts must be positive")
        self.synth = synth
        self.gen_ref = gen_ref
        self.first_chunk_tokens = first_chunk_tokens
        self.chunk_tokens = chunk_tokens
        self._seed = int(seed)
        self._rng = torch.Generator()
        self._rng.manual_seed(self._seed)
        raw_device = getattr(
            getattr(synth, "s3gen", None), "device", getattr(synth, "device", "cpu")
        )
        try:
            vocoder_device = torch.device(str(raw_device))
        except (RuntimeError, TypeError):
            vocoder_device = torch.device("cpu")
        self._vocoder_device = vocoder_device if vocoder_device.type in ("cuda", "mps") else None
        self._device_rng_state: torch.Tensor | None = None
        # Every token as drawn, and the ones the vocoder has a sound for. Chunk
        # borders are worked out from the number of spoken tokens.
        self.tokens: list[int] = []
        self._spoken: list[int] = []
        self.emitted_tokens = 0
        self.next_emit_at = first_chunk_tokens
        self.pending = np.zeros(0, dtype=np.float32)
        self.fade_samples = int(SAMPLE_RATE * FADE_MS / 1000)

    def push_token(self, token: int) -> FloatArray | None:
        """Add one speech token; return a chunk when an emission point is hit."""
        self.tokens.append(int(token))
        if token >= generate.SPEECH_IDS:
            return None
        self._spoken.append(int(token))
        if len(self._spoken) >= self.next_emit_at:
            chunk = self._emit(self.next_emit_at, final=False)
            self.next_emit_at += self.chunk_tokens
            return chunk
        return None

    def finish(self) -> list[FloatArray]:
        """Emit the remaining tokens and held crossfade tail, if any."""
        chunks: list[FloatArray] = []
        if self.emitted_tokens < len(self._spoken):
            chunks.append(self._emit(len(self._spoken), final=True))
        if len(self.pending) > 0:
            chunks.append(self._flush())
        return chunks

    def _flush(self) -> FloatArray:
        """Emit the held-back crossfade tail as the final chunk."""
        chunk, self.pending = self.pending, np.zeros(0, dtype=np.float32)
        return self.synth._watermark(chunk)

    def _merge(self, wav: FloatArray) -> FloatArray:
        """Join the held tail and the new segment with a 20 ms crossfade."""
        fade = self.fade_samples
        if len(self.pending) >= fade and len(wav) >= fade:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            blended = self.pending[-fade:] * (1.0 - ramp) + wav[:fade] * ramp
            return np.concatenate([blended, wav[fade:]])
        return np.concatenate([self.pending, wav])

    def _emit(self, tokens_until: int, *, final: bool) -> FloatArray:
        # Vocoding draws noise from the global CPU RNG and, on MPS/CUDA, the
        # device RNG. Each emitter owns a generator seeded from its request
        # seed and a fork/seed of the device RNG around each vocoder call, so
        # batch mates, prior global history and the caller's RNG state cannot
        # change a request's audio; both RNG states are restored afterwards.
        previous_rng = torch.get_rng_state()
        torch.set_rng_state(self._rng.get_state())
        device = self._vocoder_device
        device_fork: Any = None
        try:
            if device is not None:
                device_mod = getattr(torch, device.type)
                device_index = device.index if device.index is not None else 0
                device_fork = torch.random.fork_rng(devices=[device_index], device_type=device.type)
                device_fork.__enter__()
                device_state = self._device_rng_state
                if device_state is None:
                    generator = torch.Generator(device=device)
                    generator.manual_seed(self._seed)
                    device_state = generator.get_state()
                device_mod.set_rng_state(device_state, device)
            start = self.emitted_tokens
            context_start = max(0, start - LEFT_CONTEXT_TOKENS)
            segment = torch.tensor(self._spoken[context_start:tokens_until], dtype=torch.int64)
            with getattr(self.synth, "_fast_vocoder", contextlib.nullcontext)():
                wav = generate.vocode_speech_tokens(self.synth.s3gen, segment, self.gen_ref)
            if device is not None:
                self._device_rng_state = getattr(torch, device.type).get_rng_state(device)
            if context_start < start:
                context_share = (start - context_start) / (tokens_until - context_start)
                context_samples = int(round(len(wav) * context_share))
                # The crossfade consumes the held tail, which covers exactly the
                # last `fade` samples before `start`; keeping them in the new
                # segment makes the concatenated chunks match the offline length.
                compensate = min(len(self.pending), self.fade_samples)
                wav = wav[max(0, context_samples - compensate) :]
            combined = self._merge(np.asarray(wav, dtype=np.float32))
            if final:
                chunk, self.pending = combined, np.zeros(0, dtype=np.float32)
            else:
                chunk, self.pending = (
                    combined[: -self.fade_samples],
                    combined[-self.fade_samples :],
                )
            self.emitted_tokens = tokens_until
            self._rng.set_state(torch.get_rng_state())
            return self.synth._watermark(chunk)
        finally:
            if device_fork is not None:
                device_fork.__exit__(None, None, None)
            torch.set_rng_state(previous_rng)


class ChatterboxStream(Iterator[FloatArray]):
    """A cancelable chunk iterator over incrementally decoded speech tokens.

    `close()` sets a flag the producer checks after every decoded token, so a
    cancelled request stops within a token and never does more than one chunk of
    extra work.
    """

    def __init__(
        self,
        synth: ChatterboxSynth,
        req: SynthRequest,
        first_chunk_tokens: int,
        chunk_tokens: int,
    ) -> None:
        if first_chunk_tokens <= 0 or chunk_tokens <= 0:
            raise ValueError("chunk token counts must be positive")
        self.synth = synth
        self.req = req
        self.first_chunk_tokens = first_chunk_tokens
        self.chunk_tokens = chunk_tokens
        self._text_tokens, self._cond, self._gen_ref = synth._prepare_stream(req)
        self._decoder: Any = synth._decode_tokens(self._text_tokens, self._cond, req)
        self._emitter = StreamEmitter(
            synth, self._gen_ref, first_chunk_tokens, chunk_tokens, seed=req.seed
        )
        self._decoder_done = False
        self._closed = False
        self._finished = False
        self._remaining: list[FloatArray] = []

    @property
    def _tokens(self) -> list[int]:
        return self._emitter.tokens

    def __iter__(self) -> ChatterboxStream:
        return self

    def close(self) -> None:
        """Cancel: the producer stops at the next decoded token."""
        self._closed = True
        self._decoder.close()

    def __next__(self) -> FloatArray:
        try:
            return self._next_chunk()
        except StopIteration:
            raise
        except BaseException:
            # An error while vocoding leaves the decode generator suspended;
            # closing it restores the backbone attention state immediately.
            self.close()
            raise

    def _next_chunk(self) -> FloatArray:
        while True:
            if self._closed:
                raise StopIteration
            if self._remaining:
                return self._remaining.pop(0)
            if self._decoder_done:
                if not self._finished:
                    self._finished = True
                    self._remaining = self._emitter.finish()
                if self._remaining:
                    return self._remaining.pop(0)
                raise StopIteration
            token = next(self._decoder, None)
            if token is None:
                self._decoder_done = True
                continue
            chunk = self._emitter.push_token(int(token))
            if chunk is not None:
                return chunk


class ChatterboxSynth:
    """The project's `StreamingSynthesizer` over a loaded V3 stack.

    `base_only` is True when `assets/tokenizer/added_tokens.json` does not
    exist: the base system is fully usable and `system="ft"` raises
    `UnsupportedLanguageError` until the tokenizer is extended.
    """

    sample_rate = SAMPLE_RATE
    watermarked = True
    base_only: bool

    def __init__(
        self,
        source: ChatterboxV3 | ModelConfig,
        *,
        device: str | None = None,
        tokenizer_dir: str | Path = Path("assets/tokenizer"),
        adapter_dir: str | Path | None = Path("artifacts/adapters"),
        voices_path: str | Path | None = None,
        language_configs: dict[str, LanguageConfig] | None = None,
        watermarker: Any | None = None,
        row_table: rows.TextRowTable | None = None,
        repetition_stop: RepetitionStopValue | None = None,
        decoder: DecoderChoice | None = None,
        spell_out_numbers: bool | None = None,
    ) -> None:
        # Before the model, which takes much longer to load than a wrong name to notice.
        if isinstance(adapter_dir, str) and adapter_dir.startswith("hf://"):
            from polyglot_tts.model.adapters import resolve_adapter_source

            location = resolve_adapter_source(adapter_dir, tokenizer_dir=tokenizer_dir)
            adapter_dir = location.root
            if location.tokenizer_dir is not None:
                tokenizer_dir = location.tokenizer_dir
        bundle = (
            load_chatterbox(source, device=device) if isinstance(source, ModelConfig) else source
        )
        if repetition_stop is None:
            if isinstance(source, ModelConfig):
                repetition_stop = source.repetition_stop
            else:
                repetition_stop = getattr(bundle, "repetition_stop", None)
        self._repetition_rule: RepetitionStopRule = parse_repetition_stop(repetition_stop)
        self.repetition_stop: RepetitionStopValue = self._repetition_rule.canonical()
        if spell_out_numbers is None:
            spell_out_numbers = isinstance(source, ModelConfig) and source.spell_out_numbers
        self.spell_out_numbers = spell_out_numbers
        self._bundle = bundle
        self.t3 = bundle.t3
        self.s3gen = bundle.s3gen
        self.ve = bundle.ve
        self.device = bundle.device
        expected_revision = source.revision if isinstance(source, ModelConfig) else None
        self._base_raw = bundle.tokenizer.tokenizer
        self._adapter_dir = Path(adapter_dir) if adapter_dir is not None else None
        self._voices_path = voices_path
        self._language_configs = (
            language_configs
            if language_configs is not None
            else load_language_configs(_find_repo_file(Path("configs") / "languages"))
        )
        self._assets_dir = _resolve_assets_dir(tokenizer_dir)
        self.base_only = self._assets_dir is None
        if self._assets_dir is None:
            if row_table is not None:
                raise ValueError(
                    f"a row table was given but no tokenizer assets were found under "
                    f"{tokenizer_dir}; extend the tokenizer first"
                )
            self._plan: tokenizer_ext.ExtensionPlan | None = None
            self._extended: tokenizer_ext.ExtendedTokenizer | None = None
            self.row_table: rows.TextRowTable | None = None
            self._warnings: list[str] = []
            self._base_revision = expected_revision
            logger.warning(
                "no tokenizer assets under %s: starting in base-only mode; "
                "system='ft' will report no fine-tuned adapter",
                tokenizer_dir,
            )
        else:
            assets_dir = self._assets_dir
            self._plan = tokenizer_ext.load_plan(assets_dir)
            self._extended = tokenizer_ext.load_extended_tokenizer(assets_dir)
            self._base_revision = (
                expected_revision if expected_revision is not None else self._plan.base_revision
            )
            if row_table is not None:
                # The model was already extended (for example by the trainer on
                # the same bundle); reuse its table instead of resizing twice.
                self.row_table = row_table
                self._warnings = []
            else:
                base_vocab = {
                    token: token_id
                    for token, token_id in self._extended.vocab.items()
                    if token_id < self._plan.base_vocab_size
                }
                self.row_table = rows.resize_text_rows(
                    self.t3,
                    self._plan.extended_vocab_size,
                    new_ids=[entry.id for entry in self._plan.new_tokens],
                )
                self._warnings = warmstart.apply_warmstart(self.t3, self._plan, base_vocab)
                self.row_table.capture_pristine()
        self._injected: list[str] = []
        self._active_language: str | None = None
        self._voice_conditionals: dict[str, tuple[Any, dict[str, Any]]] = {}
        self._stream_conditionals: dict[str, tuple[torch.Tensor, dict[str, Any]]] = {}
        self._voice_registry: voice_registry.VoiceRegistry | None = None
        self._token_cache: OrderedDict[tuple[str, str, str], torch.Tensor] = OrderedDict()
        self._adapter_rows: dict[str, rows.TextRows] = {}
        self._lora_controller: lora.LoraController | None = None
        if decoder is None:
            decoder = source.decoder if isinstance(source, ModelConfig) else "auto"
        self._mlx_weights: Any = None
        self.decoder = self._choose_decoder(decoder)
        self._mel_solver = self._choose_mel_solver()
        if watermarker is not None:
            self._watermarker = watermarker
        else:
            import perth

            self._watermarker = perth.PerthImplicitWatermarker()

    def _choose_decoder(self, choice: DecoderChoice) -> Literal["mlx", "torch"]:
        """Pick what runs the speech transformer and copy its weights if needed."""
        if choice == "torch" or (choice == "auto" and self.device != "mps"):
            return "torch"
        from polyglot_tts.model.mlx_backbone import MlxUnavailableError, MlxWeights

        try:
            self._mlx_weights = MlxWeights(self.t3)
        except MlxUnavailableError as exc:
            if choice == "mlx":
                raise
            logger.warning("decoding speech with PyTorch, which is slower: %s", exc)
            return "torch"
        return "mlx"

    def _choose_mel_solver(self) -> Any:
        """MLX for the vocoder's diffusion steps, wherever it runs the decoder."""
        if self.decoder != "mlx" or not hasattr(self.s3gen, "flow"):
            return None
        from polyglot_tts.model.mlx_backbone import MlxUnavailableError
        from polyglot_tts.model.mlx_vocoder import MlxMelSolver

        try:
            return MlxMelSolver(self.s3gen)
        except MlxUnavailableError as exc:
            logger.warning("the vocoder runs in PyTorch, which is slower: %s", exc)
            return None

    def _fast_vocoder(self) -> contextlib.AbstractContextManager[None]:
        solver = getattr(self, "_mel_solver", None)
        return contextlib.nullcontext() if solver is None else solver.installed()

    @classmethod
    def from_config(
        cls,
        *,
        model_config_path: str | Path | None = None,
        tokenizer_dir: str | Path = Path("assets/tokenizer"),
        adapter_dir: str | Path | None = Path("artifacts/adapters"),
        voices_path: str | Path | None = None,
        device: str | None = None,
        model_config: ModelConfig | None = None,
        repetition_stop: RepetitionStopValue | None = None,
        decoder: DecoderChoice | None = None,
    ) -> ChatterboxSynth:
        """Load the pinned base model and build the synthesizer."""
        config = model_config
        if config is None:
            path = (
                Path(model_config_path)
                if model_config_path is not None
                else _find_repo_file(Path("configs") / "model.yaml")
            )
            config = load_model_config(path)
        return cls(
            config,
            device=device,
            tokenizer_dir=tokenizer_dir,
            adapter_dir=adapter_dir,
            voices_path=voices_path,
            repetition_stop=repetition_stop,
            decoder=decoder,
        )

    def languages(self) -> list[str]:
        return list(LANGUAGES)

    def _loaded_registry(self) -> voice_registry.VoiceRegistry:
        if self._voice_registry is None:
            self._voice_registry = voice_registry.load_registry(self._voices_path)
        return self._voice_registry

    def _voice(self, voice_id: str) -> Voice:
        registry = self._loaded_registry()
        try:
            return registry.voices[voice_id]
        except KeyError:
            raise UnknownVoiceError(f"unknown voice_id: {voice_id!r}") from None

    def voices(self) -> list[str]:
        ids = sorted(self._loaded_registry().voices)
        if voice_registry.DEFAULT_VOICE in ids:
            ids.remove(voice_registry.DEFAULT_VOICE)
            ids.insert(0, voice_registry.DEFAULT_VOICE)
        return ids

    def _validate(self, req: SynthRequest) -> Voice:
        if req.language not in LANGUAGES:
            raise UnsupportedLanguageError(f"unsupported language: {req.language!r}")
        voice = self._voice(req.voice_id)
        if not has_words(req.text):
            raise NothingToSayError("nothing to say: the text has no letter or digit")
        if len(req.text) > MAX_TEXT_CHARS:
            raise TextTooLongError(
                f"text is {len(req.text)} characters; the limit is {MAX_TEXT_CHARS}"
            )
        if self.spell_out_numbers and len(spoken := self._spoken_text(req)) > MAX_SPOKEN_CHARS:
            raise TextTooLongError(
                f"text is {len(spoken)} characters with its numbers written as words; "
                f"the limit is {MAX_SPOKEN_CHARS}"
            )
        return voice

    def _adapter_language_dir(self, language: str) -> Path:
        """Resolve `<root>/<language>`, or the root itself if it is that language's adapter."""
        assert self._adapter_dir is not None
        nested = self._adapter_dir / language
        if (nested / lora.ADAPTER_SUBDIR).is_dir():
            return nested
        if (
            (self._adapter_dir / lora.ADAPTER_SUBDIR).is_dir()
            and (self._adapter_dir / "text_rows.safetensors").is_file()
            and lora.load_meta(self._adapter_dir).get("lang") == language
        ):
            return self._adapter_dir
        return nested

    def _ensure_adapter(self, language: str) -> bool:
        if language in self._injected:
            return False
        if self._extended is None:
            raise UnsupportedLanguageError(f"no fine-tuned adapter for {language}")
        if language in getattr(self.t3.tfmr, "peft_config", {}):
            self._injected.append(language)
            self._lora_controller = None
            return False
        if self._adapter_dir is None:
            raise UnsupportedLanguageError(f"no fine-tuned adapter for {language}")
        adapter_root = self._adapter_language_dir(language)
        lora_dir = adapter_root / lora.ADAPTER_SUBDIR
        if not (lora_dir / "adapter_config.json").is_file():
            raise UnsupportedLanguageError(f"no fine-tuned adapter for {language}")
        meta = lora.load_meta(adapter_root)
        expected_sha = (
            tokenizer_ext.tokenizer_sha256(self._assets_dir)
            if self._assets_dir is not None
            else None
        )
        actual_sha = meta.get("tokenizer_sha256")
        if expected_sha is None or actual_sha != expected_sha:
            raise ValueError(
                f"adapter {language} tokenizer_sha256 mismatch: "
                f"expected {expected_sha!r}, got {actual_sha!r}"
            )
        actual_revision = meta.get("base_revision")
        if self._base_revision is not None and actual_revision != self._base_revision:
            raise ValueError(
                f"adapter {language} base_revision mismatch: "
                f"expected {self._base_revision!r}, got {actual_revision!r}"
            )
        lora.inject_saved_adapter(self.t3.tfmr, language, lora_dir)
        self._injected.append(language)
        self._lora_controller = None
        return True

    def _controller(self) -> lora.LoraController:
        if self._lora_controller is None:
            self._lora_controller = lora.LoraController(self.t3.tfmr, list(self._injected))
        return self._lora_controller

    def _rollback_activation(
        self, language: str, previous: str | None, newly_injected: bool, rows_attempted: bool
    ) -> None:
        if self._injected:
            with contextlib.suppress(Exception):
                self._controller().deactivate()
        if newly_injected:
            if language in self._injected:
                self._injected.remove(language)
            with contextlib.suppress(Exception):
                lora.remove_adapter(self.t3.tfmr, language)
            self._adapter_rows.pop(language, None)
        self._lora_controller = None
        if rows_attempted and self.row_table is not None:
            previous_rows = self._adapter_rows.get(previous) if previous is not None else None
            with contextlib.suppress(Exception):
                if previous_rows is not None:
                    self.row_table.activate_rows(previous_rows)
                else:
                    self.row_table.restore_pristine()
        if previous is not None:
            with contextlib.suppress(Exception):
                self._controller().activate(previous)
        self._active_language = previous

    def _activate_language(self, language: str) -> None:
        if self._active_language == language:
            return
        previous = self._active_language
        if language not in self._injected and language not in getattr(
            self.t3.tfmr, "peft_config", {}
        ):
            if self._extended is None or self._adapter_dir is None:
                raise UnsupportedLanguageError(f"no fine-tuned adapter for {language}")
            lora_dir = self._adapter_language_dir(language) / lora.ADAPTER_SUBDIR
            if not (lora_dir / "adapter_config.json").is_file():
                raise UnsupportedLanguageError(f"no fine-tuned adapter for {language}")
        adapter_rows = None
        if self._adapter_dir is not None and self.row_table is not None:
            adapter_rows = self._adapter_rows.get(language)
            if adapter_rows is None:
                adapter_rows = lora.load_adapter_rows(self._adapter_language_dir(language))
        newly_injected = False
        try:
            newly_injected = self._ensure_adapter(language)
            # Newly injected PEFT LoRA layers start in training mode, which
            # would apply adapter dropout during fine-tuned inference.
            self.t3.eval()
            self._controller().activate(language)
            if adapter_rows is not None and self.row_table is not None:
                self.row_table.activate_rows(adapter_rows)
                self._adapter_rows[language] = adapter_rows
            self._active_language = language
        except BaseException:
            self._rollback_activation(
                language,
                previous,
                newly_injected,
                rows_attempted=adapter_rows is not None and self.row_table is not None,
            )
            raise

    def _deactivate(self) -> None:
        # Disable every LoRA layer present, not only adapters injected by this
        # synthesizer: reusing a trainer's model starts with its adapter active
        # while `_injected` and `_active_language` are still empty.
        self._controller().deactivate()
        if self.row_table is not None:
            self.row_table.restore_pristine()
        self._active_language = None

    def _conditionals(
        self, voice_id: str, *, voice: Voice | None = None
    ) -> tuple[Any, dict[str, Any]]:
        resolved = self._voice(voice_id) if voice is None else voice
        if resolved.source == "bundled":
            return self._bundle.conds.t3, self._bundle.conds.gen
        if voice_id in self._voice_conditionals:
            return self._voice_conditionals[voice_id]
        if not resolved.audio:
            raise FileNotFoundError(f"the recording voice {voice_id!r} has no audio path")
        from chatterbox.models.t3.modules.cond_enc import T3Cond

        audio = load_audio(resolved.audio, target_sr=SAMPLE_RATE)
        samples = np.ascontiguousarray(
            audio.samples[: SAMPLE_RATE * MAX_PROMPT_SECONDS], dtype=np.float32
        )
        ref_16k = resample(Audio(samples=samples, sample_rate=SAMPLE_RATE), 16000).samples
        gen_ref = self.s3gen.embed_ref(
            torch.from_numpy(samples),
            SAMPLE_RATE,
            device=self.device,
        )
        tokens, _ = self.s3gen.tokenizer.forward([ref_16k[: 6 * 16000]], max_len=150)
        embedding = torch.from_numpy(
            np.asarray(self.ve.embeds_from_wavs([ref_16k], sample_rate=16000), dtype=np.float32)
        ).mean(dim=0, keepdim=True)
        cond = T3Cond(
            speaker_emb=embedding.to(self.device),
            cond_prompt_speech_tokens=torch.atleast_2d(tokens).to(  # type: ignore[no-untyped-call]
                self.device
            ),
            emotion_adv=0.5 * torch.ones(1, 1, 1, device=self.device),
        )
        self._voice_conditionals[voice_id] = (cond, gen_ref)
        return cond, gen_ref

    def _fresh_cond(self, cond: Any) -> Any:
        """A per-request `T3Cond`: `prepare_conditioning` mutates the object."""
        from chatterbox.models.t3.modules.cond_enc import T3Cond

        prompts = cond.cond_prompt_speech_tokens
        emotion = cond.emotion_adv
        return T3Cond(
            speaker_emb=cond.speaker_emb.clone(),
            cond_prompt_speech_tokens=None if prompts is None else prompts.clone(),
            emotion_adv=(emotion.clone() if torch.is_tensor(emotion) else emotion),
        )

    def _spoken_text(self, req: SynthRequest) -> str:
        """NFC text in the language's canonical letters, numbers as words if asked."""
        text = normalize_source_text(req.text, req.language)
        return spell_out_numbers(text, req.language) if self.spell_out_numbers else text

    def _text_tokens(self, req: SynthRequest) -> torch.Tensor:
        # All synthesis paths share this encoder.
        text = self._spoken_text(req)
        key = (req.system, req.language, text)
        cached = self._token_cache.get(key)
        if cached is not None:
            self._token_cache.move_to_end(key)
            return cached.clone()
        start = self.t3.hp.start_text_token
        stop = self.t3.hp.stop_text_token
        if req.system == "ft":
            if self._extended is None:
                raise UnsupportedLanguageError(f"no fine-tuned adapter for {req.language}")
            tokens = generate.text_tokens_for_inference(
                self._extended.tokenizer,
                text,
                req.language,
                start,
                stop,
                nfkd_normalize=False,
            )
        else:
            proxy = self._language_configs[req.language].proxy_lang
            tokens = generate.text_tokens_for_inference(
                self._base_raw, text, proxy, start, stop, nfkd_normalize=True
            )
        self._token_cache[key] = tokens
        while len(self._token_cache) > TOKEN_CACHE_SIZE:
            self._token_cache.popitem(last=False)
        return tokens.clone()

    def _select_system(self, req: SynthRequest) -> None:
        if req.system == "ft":
            self._activate_language(req.language)
        else:
            self._deactivate()

    def _stream_conditioning(
        self, voice_id: str, *, voice: Voice
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        cached = self._stream_conditionals.get(voice_id)
        if cached is not None:
            return cached
        cond, gen_ref = self._conditionals(voice_id, voice=voice)
        fresh = self._fresh_cond(cond)
        with torch.no_grad():
            cond_emb = self.t3.prepare_conditioning(fresh).detach()
        pair = (cond_emb, gen_ref)
        self._stream_conditionals[voice_id] = pair
        return pair

    def _prefill_embeds(
        self,
        cond_emb: torch.Tensor,
        text_tokens: torch.Tensor,
        speech_tokens: torch.Tensor,
        cfg_weight: float,
    ) -> tuple[torch.Tensor, int]:
        """Build prefill embeddings with a cached conditioning embedding."""
        t3 = self.t3
        text_emb = t3.text_emb(text_tokens)
        if cfg_weight > 0.0 and not t3.is_gpt:
            text_emb[1].zero_()
        speech_emb = t3.speech_emb(speech_tokens)
        if t3.hp.input_pos_emb == "learned":
            text_emb = text_emb + t3.text_pos_emb(text_tokens)
            speech_emb = speech_emb + t3.speech_pos_emb(speech_tokens)
        len_cond = cond_emb.size(1)
        if cond_emb.size(0) != text_emb.size(0):
            cond_emb = cond_emb.expand(text_emb.size(0), -1, -1)
        embeds = torch.stack(
            [
                torch.cat((ce, te, se))
                for ce, te, se in zip(cond_emb, text_emb, speech_emb, strict=True)
            ]
        )
        return embeds, int(len_cond)

    def _prepare_stream(
        self, req: SynthRequest
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        voice = self._validate(req)
        self._select_system(req)
        cond_emb, gen_ref = self._stream_conditioning(req.voice_id, voice=voice)
        return self._text_tokens(req), cond_emb, gen_ref

    def _watermark(self, samples: FloatArray) -> FloatArray:
        """Watermark one chunk, padding tiny tails for the watermarker.

        Perth cannot process a buffer shorter than roughly 32 ms (its STFT
        reflect-pads by half the FFT window), and a stream's final crossfade
        tail is only 20 ms. Buffers below `WATERMARK_MIN_SAMPLES` are
        zero-padded before watermarking and trimmed back afterwards, so the
        returned length is the input length while every real sample still
        carries the watermark.
        """
        audio = np.asarray(samples, dtype=np.float32)
        if len(audio) == 0:
            return np.zeros(0, dtype=np.float32)
        padded = audio
        if len(padded) < WATERMARK_MIN_SAMPLES:
            padded = np.pad(padded, (0, WATERMARK_MIN_SAMPLES - len(padded)))
        watermarked = self._watermarker.apply_watermark(padded, sample_rate=WATERMARK_SAMPLE_RATE)
        result = np.asarray(watermarked, dtype=np.float32)
        return result[: len(audio)]

    def synthesize(self, req: SynthRequest) -> SynthResult:
        """Offline synthesis: one decode, one vocode, one watermark pass."""
        started = time.perf_counter()
        text_tokens, cond_emb, gen_ref = self._prepare_stream(req)
        tokens = self._generate(
            text_tokens,
            cond_emb,
            seed=req.seed,
            temperature=req.temperature,
            cfg_weight=req.cfg_weight,
            adapter=self._active_language,
        )
        with self._fast_vocoder():
            wav = generate.vocode_speech_tokens(self.s3gen, tokens, gen_ref)
        samples = self._watermark(np.asarray(wav, dtype=np.float32))
        return SynthResult(
            audio=Audio(samples=samples, sample_rate=SAMPLE_RATE),
            n_speech_tokens=int(tokens.numel()),
            compute_s=time.perf_counter() - started,
        )

    def synthesize_anchor(
        self, text: str, *, voice_id: str = "default", seed: int = 1337
    ) -> SynthResult:
        """A fixed English sentence from the base model in one preset voice."""
        started = time.perf_counter()
        voice = self._voice(voice_id)
        self._deactivate()
        cond_emb, gen_ref = self._stream_conditioning(voice_id, voice=voice)
        text_tokens = generate.text_tokens_for_inference(
            self._base_raw,
            normalize_source_text(text, ANCHOR_LANGUAGE),
            ANCHOR_LANGUAGE,
            self.t3.hp.start_text_token,
            self.t3.hp.stop_text_token,
            nfkd_normalize=True,
        )
        tokens = self._generate(
            text_tokens, cond_emb, seed=seed, temperature=0.8, cfg_weight=0.5, adapter=None
        )
        with self._fast_vocoder():
            wav = generate.vocode_speech_tokens(self.s3gen, tokens, gen_ref)
        samples = self._watermark(np.asarray(wav, dtype=np.float32))
        return SynthResult(
            audio=Audio(samples=samples, sample_rate=SAMPLE_RATE),
            n_speech_tokens=int(tokens.numel()),
            compute_s=time.perf_counter() - started,
        )

    def stream(
        self,
        req: SynthRequest,
        first_chunk_tokens: int = 25,
        chunk_tokens: int = 50,
    ) -> Iterator[FloatArray]:
        """Chunked synthesis; `close()` cancels the producer."""
        torch.manual_seed(req.seed)
        return ChatterboxStream(self, req, first_chunk_tokens, chunk_tokens)

    @property
    def mixes_languages(self) -> bool:
        """Whether requests in different languages and systems can share a batch."""
        return self.decoder == "mlx"

    def start_batch(
        self,
        requests: Sequence[SynthRequest],
        *,
        first_chunk_tokens: int = 25,
        chunk_tokens: int = 50,
    ) -> ChatterboxBatchStream:
        """Start one micro-batched streaming session for compatible requests."""
        from polyglot_tts.model.batch import ChatterboxBatchStream

        return ChatterboxBatchStream(
            self,
            requests,
            first_chunk_tokens=first_chunk_tokens,
            chunk_tokens=chunk_tokens,
        )

    def _decode_tokens(
        self, text_tokens: torch.Tensor, cond_emb: torch.Tensor, req: SynthRequest
    ) -> Iterator[int]:
        """Decode one request's speech tokens, one at a time.

        The backbone's hooks and attention config are restored however the
        generator exits: completion, `close()`, or an exception.
        """
        yield from self._decode(
            text_tokens,
            cond_emb,
            self._sampler(req.seed, req.temperature, req.cfg_weight),
            cfg_weight=req.cfg_weight,
            adapter=self._active_language,
        )

    def _sampler(self, seed: int, temperature: float, cfg_weight: float) -> decode.SpeechSampler:
        return decode.SpeechSampler(
            seed=seed,
            temperature=temperature,
            cfg_weight=cfg_weight,
            start_token=int(self.t3.hp.start_speech_token),
            device=str(self.t3.device),
        )

    def _decode(
        self,
        text_tokens: torch.Tensor,
        cond_emb: torch.Tensor,
        sampler: decode.SpeechSampler,
        *,
        cfg_weight: float,
        adapter: str | None,
    ) -> Iterator[int]:
        t3 = self.t3
        embeds = self._prompt(text_tokens, cond_emb, sampler, cfg_weight=cfg_weight)
        with self._backbone(adapter) as backbone:
            yield from decode.decode_tokens(
                backbone,
                sampler,
                embeds,
                stop_token=int(t3.hp.stop_speech_token),
                max_new_tokens=generate.MAX_NEW_TOKENS,
            )

    def _prompt(
        self,
        text_tokens: torch.Tensor,
        cond_emb: torch.Tensor,
        sampler: decode.SpeechSampler,
        *,
        cfg_weight: float,
    ) -> torch.Tensor:
        """What the transformer reads first; also tells the sampler where the text is."""
        t3 = self.t3
        with torch.no_grad():
            text_tokens = text_tokens.to(t3.device)
            initial = t3.hp.start_speech_token * torch.ones_like(text_tokens[:, :1])
            embeds, len_cond = self._prefill_embeds(cond_emb, text_tokens, initial, cfg_weight)
            start = t3.speech_emb(initial[:1]) + t3.speech_pos_emb.get_fixed_embedding(0)
            embeds = torch.cat([embeds, torch.cat([start, start])], dim=1)
        sampler.analyzer = decode.new_analyzer(
            t3, len_cond, int(text_tokens.size(-1)), self._repetition_rule
        )
        return embeds

    def _backbone(self, adapter: str | None) -> AbstractContextManager[decode.Backbone]:
        """A fresh transformer pass for one request, on the fastest engine here."""
        if self.decoder == "mlx":
            from polyglot_tts.model.mlx_backbone import MlxBackbone

            return contextlib.nullcontext(MlxBackbone(self._mlx_weights, adapter))
        return decode.TorchBackbone(self.t3)

    def _generate(
        self,
        text_tokens: torch.Tensor,
        cond_emb: torch.Tensor,
        *,
        seed: int,
        temperature: float,
        cfg_weight: float,
        adapter: str | None,
    ) -> torch.Tensor:
        """All speech tokens of one offline request."""
        sampler = self._sampler(seed, temperature, cfg_weight)
        tokens = list(
            self._decode(text_tokens, cond_emb, sampler, cfg_weight=cfg_weight, adapter=adapter)
        )
        # The offline vocoder draws its noise from the GPU's global generator,
        # continuing where the token draws stopped.
        state = sampler.gpu_rng_state()
        if state is not None:
            torch.mps.set_rng_state(state)
        return torch.tensor(tokens, dtype=torch.int64)
