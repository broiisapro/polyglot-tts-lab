"""When a Whisper backend transcribes a passage again, and that retries repeat."""

from __future__ import annotations

import importlib
import json
import sys
import types
import weakref
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from polyglot_tts.eval import asr
from polyglot_tts.eval.asr import FasterWhisperBackend, MlxWhisperBackend, is_repetitive
from polyglot_tts.schemas import AsrInfo
from tests.eval.whisper_stubs import install_faster_whisper, install_mlx_whisper
from tests.fixtures.synth import sine

TAMIL = json.loads(
    (Path(__file__).parent / "tamil_compressible_sentences.json").read_text(encoding="utf-8")
)["sentences"]
AUDIO = sine(1000.0, 0.5, sample_rate=16000)
LOOPS = {
    "tamil": "அவர்களில் பலரும் " * 10,
    "latin": "thank you for watching " * 10,
    "punjabi": "ਇਹ ਇੱਕ ਵਾਕ ਹੈ " * 10,
}


def bytes_ratio(text: str) -> float:
    encoded = text.encode("utf-8")
    return len(encoded) / len(zlib.compress(encoded))


def test_the_tamil_sentences_are_the_ones_the_byte_limit_rejected() -> None:
    assert len(TAMIL) == 20
    assert all(bytes_ratio(text) > 2.4 for text in TAMIL.values())


@pytest.mark.parametrize("utt_id", sorted(TAMIL))
def test_a_correct_tamil_sentence_is_not_repetitive(utt_id: str) -> None:
    assert not is_repetitive(TAMIL[utt_id])


@pytest.mark.parametrize("name", sorted(LOOPS))
def test_a_repeated_phrase_is_repetitive_in_every_script(name: str) -> None:
    assert is_repetitive(LOOPS[name])


def test_a_loop_at_the_end_of_a_correct_sentence_is_found() -> None:
    sentence = "ਇਹ ਪਹਿਲਾਂ ਹੀ ਬਹੁਤ ਸਾਰੇ ਲੋਕਾਂ ਨੂੰ ਪਤਾ ਸੀ ਕਿ ਮੌਸਮ ਬਦਲ ਰਿਹਾ ਹੈ"
    assert not is_repetitive(sentence)
    assert is_repetitive(sentence + " ਅਤੇ ਫਿਰ ਉਹ" * 4)


@pytest.mark.parametrize("text", ["", "   ", "a", "no, no, no", "ha ha ha", "Wait..."])
def test_short_or_emphatic_text_is_not_repetitive(text: str) -> None:
    assert not is_repetitive(text)


def test_a_row_of_dots_is_not_a_repeated_phrase() -> None:
    assert asr.phrase_repeats("Wait" + "." * 30) == 1.0


def test_the_measure_does_not_depend_on_the_script() -> None:
    latin = "the skater turns when the skates are tilted to the right"
    shifted = "".join(c if c == " " else chr(0x0B85 + ord(c) - ord("a")) for c in latin)
    assert bytes_ratio(shifted) > 1.3 * bytes_ratio(latin)
    assert asr.char_compression(shifted) == pytest.approx(asr.char_compression(latin))


# --- faster-whisper: the library's own retry loop, with a scripted model ----------


class ScriptedCt2:
    """Answers `generate` with one text per attempt."""

    def __init__(self, texts: list[str]) -> None:
        self.texts = texts
        self.temperatures: list[float] = []

    def generate(self, *_args: Any, **kwargs: Any) -> list[Any]:
        self.temperatures.append(float(kwargs.get("sampling_temperature", 0.0)))
        text = self.texts[min(len(self.temperatures), len(self.texts)) - 1]
        ids = [ord(character) for character in text]
        return [types.SimpleNamespace(sequences_ids=[ids], scores=[-0.1], no_speech_prob=0.0)]


def scripted_whisper_model(texts: list[str]) -> Any:
    module = importlib.import_module("faster_whisper.transcribe")
    tokenizer = types.SimpleNamespace(decode=lambda ids: "".join(map(chr, ids)))
    model = object.__new__(module.WhisperModel)
    model.model = ScriptedCt2(texts)
    model.time_precision = 0.02
    model.max_length = 448
    model.logger = types.SimpleNamespace(debug=lambda *_: None)

    def transcribe(_audio: Any, **kwargs: Any) -> tuple[Any, object]:
        options = types.SimpleNamespace(
            max_initial_timestamp=1.0,
            max_new_tokens=None,
            temperatures=kwargs["temperature"],
            beam_size=kwargs["beam_size"],
            best_of=5,
            patience=1,
            length_penalty=1,
            repetition_penalty=1,
            no_repeat_ngram_size=0,
            suppress_blank=True,
            suppress_tokens=[],
            compression_ratio_threshold=kwargs["compression_ratio_threshold"],
            log_prob_threshold=kwargs["log_prob_threshold"],
            no_speech_threshold=kwargs["no_speech_threshold"],
        )

        def segments() -> Any:  # lazy, as in the library
            result = model.generate_with_fallback(None, [1], tokenizer, options)[0]
            yield types.SimpleNamespace(text=tokenizer.decode(result.sequences_ids[0]))

        return segments(), object()

    model.transcribe = transcribe
    return model


def test_faster_whisper_keeps_a_correct_tamil_sentence_and_retries_a_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for utt_id, sentence in TAMIL.items():
        model = scripted_whisper_model([sentence, "garbled"])
        backend = FasterWhisperBackend()
        monkeypatch.setattr(backend, "_ensure_model", lambda model=model: model)
        assert backend.transcribe(AUDIO, "ta") == sentence.strip(), utt_id
        assert model.model.temperatures == [0.0]

    for loop in LOOPS.values():
        model = scripted_whisper_model([loop, "a better transcript"])
        backend = FasterWhisperBackend()
        monkeypatch.setattr(backend, "_ensure_model", lambda model=model: model)
        assert backend.transcribe(AUDIO, "ta") == "a better transcript"
        assert model.model.temperatures == [0.0, 0.2]


def test_faster_whisper_keeps_its_own_measure_outside_a_transcription() -> None:
    module = importlib.import_module("faster_whisper.transcribe")
    before = module.get_compression_ratio
    with asr.replaced("faster_whisper.transcribe", get_compression_ratio=len):
        assert module.get_compression_ratio is len
    assert module.get_compression_ratio is before


def test_faster_whisper_starts_every_retry_from_the_same_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The library reads its seed once per loaded model, so a used model is replaced."""
    events: list[str] = []
    loaded: list[weakref.ref[Any]] = []
    needs_retry = iter([False, True, False, False])

    class FakeWhisperModel:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            events.append("load")
            assert not [model for model in loaded if model() is not None], "two models in memory"
            loaded.append(weakref.ref(self))
            self.model = None

        def generate_with_fallback(self, *_args: Any) -> tuple[Any, float, float, float]:
            return None, -0.1, 0.2 if next(needs_retry) else 0.0, 0.0

        def transcribe(self, _audio: Any, **_kwargs: Any) -> tuple[Any, object]:
            def segments() -> Any:
                self.generate_with_fallback()
                events.append("clip")
                yield types.SimpleNamespace(text="x")

            return segments(), object()

    install_faster_whisper(monkeypatch, FakeWhisperModel)
    monkeypatch.setattr("ctranslate2.set_random_seed", lambda seed: events.append(f"seed {seed}"))
    backend = FasterWhisperBackend()
    for _ in range(4):
        backend.transcribe(AUDIO, "ta")
    seed = f"seed {asr.WHISPER_RETRY_SEED}"
    assert events == [seed, "load", "clip", "clip", seed, "load", "clip", "clip"]


# --- mlx-whisper ------------------------------------------------------------------


def test_mlx_whisper_keeps_a_correct_tamil_sentence_and_retries_a_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("mlx_whisper")
    decoding = importlib.import_module("mlx_whisper.decoding")
    transcribing = sys.modules["mlx_whisper.transcribe"]
    # The library computes the measure where it builds a result, by this name.
    assert "compression_ratio" in decoding.DecodingTask.run.__code__.co_names
    assert "categorical" in decoding.GreedyDecoder.update.__code__.co_names

    class FakeModel:
        dims = types.SimpleNamespace(n_mels=128, n_audio_ctx=1500)
        is_multilingual = True
        num_languages = 100

        def __init__(self, texts: list[str]) -> None:
            self.texts = texts
            self.temperatures: list[float] = []

        def decode(self, _segment: Any, options: Any) -> Any:
            self.temperatures.append(options.temperature)
            text = self.texts[min(len(self.temperatures), len(self.texts)) - 1]
            tokenizer = importlib.import_module("mlx_whisper.tokenizer").get_tokenizer(
                True, num_languages=100, language="ta", task="transcribe"
            )
            return decoding.DecodingResult(
                audio_features=None,
                language="ta",
                tokens=tokenizer.encode(text),
                text=text,
                avg_logprob=-0.1,
                no_speech_prob=0.0,
                temperature=options.temperature,
                compression_ratio=decoding.compression_ratio(text),
            )

    def run(texts: list[str]) -> tuple[str, list[float]]:
        model = FakeModel(texts)
        monkeypatch.setattr(transcribing.ModelHolder, "get_model", lambda *_: model)
        backend = MlxWhisperBackend(model_path="/nonexistent/model")
        return backend.transcribe(AUDIO, "ta"), model.temperatures

    for sentence in TAMIL.values():
        assert run([sentence, "garbled"]) == (sentence.strip(), [0.0])
    for loop in LOOPS.values():
        assert run([loop, "a better transcript"]) == ("a better transcript", [0.0, 0.2])


def test_mlx_whisper_retries_draw_new_and_repeatable_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The library's own compiled draw returns the same choice at every step."""
    pytest.importorskip("mlx_whisper")
    mx = pytest.importorskip("mlx.core")
    decoding = importlib.import_module("mlx_whisper.decoding")
    package = importlib.import_module("mlx_whisper")
    logits = mx.array(np.random.default_rng(5).normal(size=(1, 500)).astype(np.float32))
    draws: list[list[int]] = []

    def fake_transcribe(_audio: Any, **_kwargs: Any) -> dict[str, str]:
        draws.append([int(decoding.categorical(logits, 1.0)[0]) for _ in range(8)])
        return {"text": "x"}

    monkeypatch.setattr(package, "transcribe", fake_transcribe)
    backend = MlxWhisperBackend(model_path="/nonexistent/model")
    backend.transcribe(AUDIO, "ta")
    mx.random.normal((3,))
    backend.transcribe(AUDIO, "ta")
    assert len(set(draws[0])) > 1
    assert draws[0] == draws[1]


# --- how long a transcript may get -------------------------------------------------


def test_mlx_whisper_may_use_the_whole_decoder(monkeypatch: pytest.MonkeyPatch) -> None:
    given: dict[str, Any] = {}

    def fake_transcribe(_audio: Any, **kwargs: Any) -> dict[str, str]:
        given.update(kwargs)
        return {"text": "x"}

    install_mlx_whisper(monkeypatch, fake_transcribe)
    MlxWhisperBackend(model_path="/nonexistent/model").transcribe(AUDIO, "pa")
    assert given["sample_len"] == asr.WHISPER_MAX_TOKENS == 445


def test_the_library_stops_too_early_on_its_own_and_accepts_the_limit() -> None:
    """A tiny model with random weights never ends a sentence by itself."""
    pytest.importorskip("mlx_whisper")
    mx = pytest.importorskip("mlx.core")
    whisper = importlib.import_module("mlx_whisper.whisper")
    decoding = importlib.import_module("mlx_whisper.decoding")
    mx.random.seed(0)
    size = {"state": 8, "head": 1, "layer": 1}
    model = whisper.Whisper(
        whisper.ModelDimensions(
            n_mels=80,
            n_audio_ctx=1500,
            n_vocab=51865,
            n_text_ctx=448,
            **{f"n_audio_{name}": value for name, value in size.items()},
            **{f"n_text_{name}": value for name, value in size.items()},
        ),
        mx.float32,
    )

    def tokens(limit: int | None) -> int:
        options = decoding.DecodingOptions(language="pa", sample_len=limit, fp16=False)
        return len(decoding.decode(model, mx.zeros((3000, 80)), options).tokens)

    assert tokens(None) == 224
    assert tokens(asr.WHISPER_MAX_TOKENS) == asr.WHISPER_MAX_TOKENS


def test_the_summary_records_the_limit_where_it_is_not_the_library_s_own() -> None:
    limits = {
        name: asr.asr_info(asr.build_asr_backend(name), "pa").max_tokens
        for name in ("mlx", "faster-whisper", "faster-whisper-cuda", "recorded")
    }
    assert limits.pop("mlx") == 445
    assert set(limits.values()) == {None}


def test_scores_made_with_the_short_limit_are_not_todays() -> None:
    def scored(name: str, limit: int | None) -> bool:
        info = asr.asr_info(asr.build_asr_backend(name), "pa")
        return asr.scored_like_now(info.model_copy(update={"max_tokens": limit}), name)

    assert scored("mlx", 445)
    assert not scored("mlx", None)
    assert scored("faster-whisper-cuda", None)


def test_a_file_from_before_has_no_limit() -> None:
    old = {"backend": "mlx", "model": "m", "revision": "r", "language_forced": "pa"}
    assert AsrInfo.model_validate(old).max_tokens is None


# --- what the result files say ----------------------------------------------------


@pytest.mark.parametrize("name", ["mlx", "faster-whisper", "faster-whisper-cuda"])
def test_a_summary_names_the_retry_settings_of_a_whisper_backend(name: str) -> None:
    info = asr.asr_info(asr.build_asr_backend(name), "ta")
    assert (info.backend, info.language_forced) == (name, "ta")
    assert info.retry is not None
    assert info.retry.model_dump() == {
        "rule": "characters",
        "max_char_compression": 1.8,
        "max_phrase_repeats": 3.0,
        "logprob_threshold": -1.0,
        "no_speech_threshold": 0.6,
        "temperatures": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        "seed": 1337,
    }


def test_recorded_transcripts_have_no_retry_settings() -> None:
    assert asr.asr_info(asr.build_asr_backend("recorded"), "ta").retry is None


@pytest.mark.parametrize("command", ["evaluate_language", "evaluate_codeswitch"])
def test_both_evaluations_write_the_settings(
    command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from polyglot_tts.eval import cli

    backend = MlxWhisperBackend(model_path="/nonexistent/model")
    monkeypatch.setattr(backend, "transcribe", lambda *_args, **_kwargs: "text")
    monkeypatch.setattr(cli, "build_asr_backend", lambda *_args, **_kwargs: backend)
    monkeypatch.setattr(cli, "DEFAULT_ADAPTERS_DIR", tmp_path / "adapters")
    items = Path("tests/fixtures/fleurs_mini/pa/eval.jsonl")
    extra: dict[str, Any] = {}
    if command == "evaluate_codeswitch":
        items = Path("data/eval/codeswitch/pa.jsonl")
        extra["allow_unreviewed"] = True
    out = tmp_path / "pa.json"
    code = getattr(cli, command)(
        lang="pa",
        systems="base",
        items=items,
        out=out,
        engine="fake",
        audio_root=tmp_path / "audio",
        **extra,
    )
    assert code == 0
    assert json.loads(out.read_text(encoding="utf-8"))["asr"]["retry"]["rule"] == "characters"
