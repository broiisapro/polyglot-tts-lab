"""Synthesizer request handling, determinism, streaming and base-only mode."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from polyglot_tts.config import LANGUAGES, LoraSettings, load_language_configs
from polyglot_tts.errors import TextTooLongError, UnknownVoiceError, UnsupportedLanguageError
from polyglot_tts.model import generate, lora, rows, tokenizer_ext, warmstart
from polyglot_tts.model.synth import ChatterboxSynth
from polyglot_tts.types import SynthRequest
from tests.model.tiny import build_tiny_t3
from tests.model.tokenizer_fixture import (
    BASE_VOCAB_SIZE,
    make_base_tokenizer,
    make_extension_assets,
)

BASE_VOCAB = BASE_VOCAB_SIZE
TEXTS = {"pa": ["ਸਤ ਸ੍ਰੀ ਅਕਾਲ ਜੀ", "ਪੰਜਾਬੀ ਗੀਤ ਸੁਣੋ", "ਕਿਤਾਬ ਪੜ੍ਹੋ ਹੁਣ"]}
BASE_ONLY_TEXTS = {
    "pa": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ",
    "ta": "வணக்கம்",
    "bn": "নমস্কার",
    "ur": "السلام علیکم",
    "fa": "سلام",
    "uk": "привіт",
    "vi": "xin chào",
    "ro": "bună ziua",
}
SAMPLES_PER_TOKEN = 960
REPO_ROOT = Path(__file__).resolve().parents[2]
LANGUAGE_CONFIGS = load_language_configs(REPO_ROOT / "configs/languages")


class FakeS3Gen:
    """Deterministic vocoder: `n_tokens * 960` samples of a fixed tone."""

    device = "cpu"

    def inference(
        self, speech_tokens: torch.Tensor, ref_dict: Any = None
    ) -> tuple[torch.Tensor, None]:
        count = int(speech_tokens.numel()) * SAMPLES_PER_TOKEN
        axis = torch.arange(count, dtype=torch.float32) / 24000.0
        wav = 0.1 * torch.sin(2.0 * torch.pi * 220.0 * axis)
        return wav.unsqueeze(0), None


class FakeWatermarker:
    def __init__(self) -> None:
        self.calls = 0

    def apply_watermark(self, wav: np.ndarray[Any, Any], sample_rate: int) -> np.ndarray[Any, Any]:
        self.calls += 1
        return np.asarray(wav, dtype=np.float32)


def make_cond() -> Any:
    from chatterbox.models.t3.modules.cond_enc import T3Cond

    return T3Cond(
        speaker_emb=torch.ones(1, 256),
        cond_prompt_speech_tokens=torch.tensor([[1, 2, 3, 4]]),
        emotion_adv=0.5 * torch.ones(1, 1, 1),
    )


def save_pa_adapter(tmp_path: Path, plan: tokenizer_ext.ExtensionPlan, assets: Path) -> None:
    from polyglot_tts.model.rows import TextRows

    t3 = build_tiny_t3(BASE_VOCAB)
    table = rows.resize_text_rows(
        t3, plan.extended_vocab_size, new_ids=[entry.id for entry in plan.new_tokens]
    )
    extended = tokenizer_ext.load_extended_tokenizer(assets)
    base_vocab = {
        token: token_id
        for token, token_id in extended.vocab.items()
        if token_id < plan.base_vocab_size
    }
    warmstart.apply_warmstart(t3, plan, base_vocab)
    table.capture_pristine()
    controller = lora.inject_lora(t3, LoraSettings(r=4, alpha=8, dropout=0.0), ["pa"])
    controller.activate("pa")
    with torch.no_grad():
        for parameter in controller.adapter_parameters():
            parameter.add_(0.05)
    pa_ids = [entry.id for entry in plan.new_tokens if "pa" in entry.languages]
    lora.save_adapter(
        tmp_path / "adapters" / "pa",
        "pa",
        t3.tfmr,
        "pa",
        TextRows(
            emb_ids=torch.tensor(pa_ids),
            emb_rows=table.emb_weight.detach()[pa_ids].clone(),
            head_rows=table.head_weight.detach()[pa_ids].clone(),
        ),
        {
            "seed": 1337,
            "tokenizer_sha256": tokenizer_ext.tokenizer_sha256(assets),
            "base_revision": json.loads(
                (assets / tokenizer_ext.ADDED_TOKENS_FILE).read_text(encoding="utf-8")
            ).get("base_revision")
            or "test-revision",
        },
    )


def make_synth(
    tmp_path: Path,
    watermarker: Any | None = None,
    *,
    base_revision: str | None = None,
) -> tuple[ChatterboxSynth, Any, Any]:
    assets, plan = make_extension_assets(tmp_path, TEXTS, base_revision=base_revision)
    raw = make_base_tokenizer(tmp_path)
    save_pa_adapter(tmp_path, plan, assets)
    t3 = build_tiny_t3(BASE_VOCAB)
    t3.eval()
    conds = SimpleNamespace(t3=make_cond(), gen={})
    bundle = SimpleNamespace(
        t3=t3,
        s3gen=FakeS3Gen(),
        ve=None,
        tokenizer=SimpleNamespace(tokenizer=tokenizer_ext.ExtendedTokenizer(raw).tokenizer),
        conds=conds,
        device="cpu",
    )
    watermarker = watermarker if watermarker is not None else FakeWatermarker()
    synth = ChatterboxSynth(
        cast(Any, bundle),
        tokenizer_dir=assets,
        adapter_dir=tmp_path / "adapters",
        voices_path=None,
        language_configs=LANGUAGE_CONFIGS,
        watermarker=watermarker,
    )
    return synth, watermarker, raw


def make_base_only_synth(tmp_path: Path) -> ChatterboxSynth:
    """A synth whose tokenizer assets do not exist anywhere."""
    raw = make_base_tokenizer(tmp_path)
    t3 = build_tiny_t3(BASE_VOCAB)
    t3.eval()
    bundle = SimpleNamespace(
        t3=t3,
        s3gen=FakeS3Gen(),
        ve=None,
        tokenizer=SimpleNamespace(tokenizer=tokenizer_ext.ExtendedTokenizer(raw).tokenizer),
        conds=SimpleNamespace(t3=make_cond(), gen={}),
        device="cpu",
    )
    return ChatterboxSynth(
        cast(Any, bundle),
        tokenizer_dir=tmp_path / "missing" / "assets",
        adapter_dir=tmp_path / "adapters",
        voices_path=None,
        language_configs=LANGUAGE_CONFIGS,
        watermarker=FakeWatermarker(),
    )


@pytest.fixture(autouse=True)
def _small_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 40)


def test_base_and_ft_use_the_right_tokenizer_and_adapter(tmp_path: Path) -> None:
    synth, _, raw = make_synth(tmp_path)
    base_req = SynthRequest(text="ਸਤ", language="pa", system="base", seed=1)
    synth.synthesize(base_req)
    assert synth._active_language is None
    base_ids = synth._text_tokens(base_req)
    base_vocab = tokenizer_ext.ExtendedTokenizer(raw).vocab
    assert int(base_ids[0, 1]) == base_vocab["[hi]"]

    ft_req = SynthRequest(text="ਸਤ", language="pa", system="ft", seed=1)
    synth.synthesize(ft_req)
    assert synth._active_language == "pa"
    assert synth._extended is not None
    ft_ids = synth._text_tokens(ft_req)
    assert int(ft_ids[0, 1]) == synth._extended.language_token_id("pa")
    assert synth._controller().active == ["pa"]


def test_ft_then_base_disables_the_adapter(tmp_path: Path) -> None:
    synth, _, _ = make_synth(tmp_path)
    synth.synthesize(SynthRequest(text="ਸਤ", language="pa", system="ft", seed=1))
    assert synth._controller().active == ["pa"]
    synth.synthesize(SynthRequest(text="ਸਤ", language="pa", system="base", seed=1))
    assert synth._controller().active == []
    assert synth._active_language is None


def test_identical_requests_are_bit_identical(tmp_path: Path) -> None:
    synth, watermarker, _ = make_synth(tmp_path)
    req = SynthRequest(text="ਸਤ ਸ੍ਰੀ", language="pa", system="ft", seed=42)
    first = synth.synthesize(req)
    second = synth.synthesize(req)
    assert np.array_equal(first.audio.samples, second.audio.samples)
    assert first.n_speech_tokens == second.n_speech_tokens
    assert first.audio.sample_rate == 24000
    assert watermarker.calls == 2
    assert ChatterboxSynth.sample_rate == 24000
    assert ChatterboxSynth.watermarked is True


def test_request_validation(tmp_path: Path) -> None:
    synth, _, _ = make_synth(tmp_path)
    with pytest.raises(UnknownVoiceError):
        synth.synthesize(SynthRequest(text="ਸਤ", language="pa", voice_id="nope"))
    with pytest.raises(UnsupportedLanguageError):
        synth.synthesize(SynthRequest(text="hello", language="xx"))
    with pytest.raises(TextTooLongError):
        synth.synthesize(SynthRequest(text="x" * 401, language="pa"))


def test_stream_covers_the_offline_duration(tmp_path: Path) -> None:
    synth, watermarker, _ = make_synth(tmp_path)
    req = SynthRequest(text="ਸਤ ਸ੍ਰੀ", language="pa", system="ft", seed=7)
    offline = synth.synthesize(req)
    chunks = list(synth.stream(req, first_chunk_tokens=20, chunk_tokens=20))
    assert len(chunks) >= 2
    streamed = np.concatenate(chunks)
    assert abs(len(streamed) - len(offline.audio.samples)) / len(offline.audio.samples) <= 0.02
    assert watermarker.calls == 1 + len(chunks)


@pytest.mark.parametrize(("first_chunk_tokens", "chunk_tokens"), [(10, 10), (20, 20), (40, 40)])
def test_stream_watermarks_tiny_final_tail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    first_chunk_tokens: int,
    chunk_tokens: int,
) -> None:
    """A 20 ms crossfade tail is watermarked without Perth's padding error."""
    import perth

    watermarker = perth.PerthImplicitWatermarker()
    synth, _, _ = make_synth(tmp_path, watermarker)

    def fixed_decode(text_tokens: Any, cond: Any, req: Any) -> Any:
        yield from range(40)

    monkeypatch.setattr(synth, "_decode_tokens", fixed_decode)
    req = SynthRequest(text="ਸਤ ਸ੍ਰੀ", language="pa", system="ft", seed=7)
    chunks = list(
        synth.stream(req, first_chunk_tokens=first_chunk_tokens, chunk_tokens=chunk_tokens)
    )

    tail_ms = 1000 * len(chunks[-1]) / 24000
    assert 1 <= tail_ms <= 40
    streamed = np.concatenate(chunks)
    detection = float(watermarker.get_watermark(streamed, sample_rate=24000))
    assert detection >= 0.9


def test_single_tiny_chunk_is_padded_and_trimmed(tmp_path: Path) -> None:
    """A chunk shorter than the watermark minimum keeps its exact length."""
    import perth

    synth, _, _ = make_synth(tmp_path, perth.PerthImplicitWatermarker())
    tiny = np.zeros(240, dtype=np.float32)

    watermarked = synth._watermark(tiny)

    assert len(watermarked) == len(tiny)


def test_stream_close_stops_the_producer(tmp_path: Path) -> None:
    synth, _, _ = make_synth(tmp_path)
    stream = synth.stream(
        SynthRequest(text="ਸਤ ਸ੍ਰੀ", language="pa", system="ft", seed=7),
        first_chunk_tokens=5,
        chunk_tokens=5,
    )
    first = next(stream)
    assert len(first) > 0
    stream_any = cast(Any, stream)
    stream_any.close()
    with pytest.raises(StopIteration):
        next(stream)
    assert stream_any._closed is True


def test_synthesize_anchor_uses_the_english_token(tmp_path: Path) -> None:
    synth, _, raw = make_synth(tmp_path)
    result = synth.synthesize_anchor("hello world", voice_id="default", seed=5)
    assert result.audio.sample_rate == 24000
    base_vocab = tokenizer_ext.ExtendedTokenizer(raw).vocab
    tokens = synth._text_tokens(SynthRequest(text="hello", language="pa", system="base"))
    assert int(tokens[0, 1]) == base_vocab["[hi]"]
    assert synth._active_language is None
    assert result.n_speech_tokens >= 0


def test_missing_adapter_for_one_language_leaves_others_alone(tmp_path: Path) -> None:
    synth, _, _ = make_synth(tmp_path)
    synth.synthesize(SynthRequest(text="ਸਤ", language="pa", system="ft", seed=1))
    with pytest.raises(UnsupportedLanguageError) as excinfo:
        synth.synthesize(SynthRequest(text="ਸਤ", language="ta", system="ft", seed=1))
    assert str(excinfo.value) == "no fine-tuned adapter for ta"
    synth.synthesize(SynthRequest(text="ਸਤ", language="pa", system="ft", seed=1))
    assert synth._active_language == "pa"


def test_base_only_mode_without_tokenizer_assets(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="polyglot_tts.model.synth"):
        synth = make_base_only_synth(tmp_path)
    assert synth.base_only is True
    assert synth._extended is None
    assert synth._plan is None
    assert synth.row_table is None
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == "polyglot_tts.model.synth"
    ]
    assert sum("base-only" in message for message in messages) == 1
    assert synth.t3.text_emb.num_embeddings == BASE_VOCAB
    assert synth.t3.text_head.out_features == BASE_VOCAB
    for lang, text in BASE_ONLY_TEXTS.items():
        result = synth.synthesize(SynthRequest(text=text, language=lang, system="base", seed=1))
        assert result.audio.sample_rate == 24000
        assert result.audio.samples.shape[0] > 0
    assert synth._active_language is None


def test_base_only_mode_rejects_ft_for_every_language(tmp_path: Path) -> None:
    synth = make_base_only_synth(tmp_path)
    for lang in LANGUAGES:
        with pytest.raises(UnsupportedLanguageError) as excinfo:
            synth.synthesize(SynthRequest(text="hello", language=lang, system="ft"))
        assert str(excinfo.value) == f"no fine-tuned adapter for {lang}"
    with pytest.raises(UnsupportedLanguageError) as stream_excinfo:
        synth.stream(SynthRequest(text="hello", language="pa", system="ft"))
    assert str(stream_excinfo.value) == "no fine-tuned adapter for pa"


def test_ft_synthesis_uses_nonzero_lora_weights(tmp_path: Path) -> None:
    synth, _, _ = make_synth(tmp_path)
    req = SynthRequest(text="ਸਤ ਸ੍ਰੀ", language="pa", system="ft", seed=42)

    def decoded() -> list[int]:
        text_tokens, cond_emb, gen_ref = synth._prepare_stream(req)
        del gen_ref
        return [int(token) for token in synth._decode_tokens(text_tokens, cond_emb, req)]

    original = decoded()
    with torch.no_grad():
        for parameter in synth._controller().adapter_parameters():
            parameter.zero_()
    assert decoded() != original


def test_base_text_is_decomposed_and_fine_tuned_text_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The base tokenizer only knows decomposed letters.

    Composed text would leave it many unknown symbols, in Vietnamese most of
    all, and make the fine-tuned model look better than it is.
    """
    synth, _, _ = make_synth(tmp_path)
    seen: list[bool] = []
    encode = tokenizer_ext.encode_text

    def spy(*args: Any, **kwargs: Any) -> list[int]:
        seen.append(kwargs["nfkd_normalize"])
        return encode(*args, **kwargs)

    monkeypatch.setattr(tokenizer_ext, "encode_text", spy)
    synth._text_tokens(SynthRequest(text="ਸਤ", language="pa", system="base", seed=1))
    synth._text_tokens(SynthRequest(text="ਸਤ", language="pa", system="ft", seed=1))
    assert seen == [True, False]
