"""Synthesizer request handling, determinism and streaming chunk math."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from polyglot_tts.config import LoraSettings, load_language_configs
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
        {"seed": 1337},
    )


def make_synth(tmp_path: Path) -> tuple[ChatterboxSynth, Any, Any]:
    assets, plan = make_extension_assets(tmp_path, TEXTS)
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
    watermarker = FakeWatermarker()
    synth = ChatterboxSynth(
        cast(Any, bundle),
        tokenizer_dir=assets,
        adapter_dir=tmp_path / "adapters",
        voices_path=None,
        language_configs=LANGUAGE_CONFIGS,
        watermarker=watermarker,
    )
    return synth, watermarker, raw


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


def test_missing_adapter_raises(tmp_path: Path) -> None:
    synth, _, _ = make_synth(tmp_path)
    with pytest.raises(FileNotFoundError):
        synth.synthesize(SynthRequest(text="ਸਤ", language="ta", system="ft", seed=1))
