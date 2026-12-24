"""Streaming first-chunk audit: cached preparation and bit-identical output."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest

from polyglot_tts.model import generate, lora
from polyglot_tts.model import voices as voices_mod
from polyglot_tts.types import SynthRequest
from tests.model.test_batched_decode import make_synth as make_multilingual_synth
from tests.model.test_synth import make_synth

# The tiny model's weights are random, so it also draws ids from 6561 up, which
# have no sound. The tokens below are as drawn. Chunk lengths and audio hashes
# were made by the baseline's own code from the tokens under 6561 alone.
FT_AUDIO = (
    [4320, 4800, 480],
    "419f1abda670b28761fb1c25bd390c98be70804a6120233515dc6fcd93f52f45",
)
BASE_AUDIO = (
    [4320, 4800, 1440],
    "f5e8072ef5aef358858555abfa1309bb1e29880d89f63899764bd851550ca551",
)
MULTILINGUAL_AUDIO = (
    [4320, 4320],
    "890370cdb377944d72cd7337e842bef75f939750cec476ab619399f157dbd3f4",
)


def _consume(synth: Any, req: SynthRequest) -> tuple[list[int], list[Any]]:
    stream = synth.stream(req, first_chunk_tokens=5, chunk_tokens=5)
    chunks = list(stream)
    return [int(token) for token in stream._tokens], chunks


@pytest.fixture(autouse=True)
def _small_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 12)


def test_streaming_outputs_are_bit_identical_to_baseline(
    tmp_path: Path,
) -> None:
    synth, _, _ = make_synth(tmp_path / "mono")
    cases: list[tuple[Literal["base", "ft"], int, list[int], tuple[list[int], str]]] = [
        (
            "ft",
            7,
            [4583, 2713, 7726, 5922, 1758, 6089, 7189, 5251, 2075, 5145, 5527, 3979],
            FT_AUDIO,
        ),
        (
            "base",
            11,
            [2979, 2660, 2546, 6646, 1022, 1166, 2109, 617, 1499, 2485, 4703, 1271],
            BASE_AUDIO,
        ),
    ]
    for system, seed, expected_tokens, (lengths, sha256) in cases:
        req = SynthRequest(text="ਸਤ ਸ੍ਰੀ ਅਕਾਲ ਜੀ", language="pa", system=system, seed=seed)
        tokens, chunks = _consume(synth, req)
        assert tokens == expected_tokens
        assert [len(chunk) for chunk in chunks] == lengths
        samples = np.concatenate(chunks).astype(np.float32)
        assert hashlib.sha256(samples.tobytes()).hexdigest() == sha256


def test_multilingual_streaming_output_is_bit_identical_to_baseline(
    tmp_path: Path,
) -> None:
    synth = make_multilingual_synth(tmp_path / "multi", multilingual=True)
    req = SynthRequest(text="hello world", language="pa", system="base", seed=13)
    tokens, chunks = _consume(synth, req)
    assert tokens == [3416, 3962, 1644, 4085, 1680, 4020, 3850, 7261, 1521, 7725, 2216, 7244]
    lengths, sha256 = MULTILINGUAL_AUDIO
    assert [len(chunk) for chunk in chunks] == lengths
    samples = np.concatenate(chunks).astype(np.float32)
    assert hashlib.sha256(samples.tobytes()).hexdigest() == sha256


def test_repeated_text_is_tokenized_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    synth, _, _ = make_synth(tmp_path)
    calls: list[str] = []
    original = generate.text_tokens_for_inference

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls.append(str(args[1]))
        return original(*args, **kwargs)

    monkeypatch.setattr(generate, "text_tokens_for_inference", counting)
    req = SynthRequest(text="ਸਤ ਸ੍ਰੀ", language="pa", system="ft", seed=3)
    _consume(synth, req)
    _consume(synth, req)
    assert calls == ["ਸਤ ਸ੍ਰੀ"]

    other = SynthRequest(text="ਸਤ", language="pa", system="ft", seed=3)
    _consume(synth, other)
    assert calls == ["ਸਤ ਸ੍ਰੀ", "ਸਤ"]


def test_repeated_streaming_request_conditions_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synth, _, _ = make_synth(tmp_path)
    calls: list[int] = []
    original = synth.t3.prepare_conditioning

    def counting(cond: Any) -> Any:
        calls.append(1)
        return original(cond)

    monkeypatch.setattr(synth.t3, "prepare_conditioning", counting)
    req = SynthRequest(text="ਸਤ ਸ੍ਰੀ", language="pa", system="ft", seed=4)
    _consume(synth, req)
    _consume(synth, req)
    assert len(calls) == 1


def test_adapter_rows_are_loaded_once_across_language_switches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synth, _, _ = make_synth(tmp_path)
    calls: list[str] = []
    original = lora.load_adapter_rows

    def counting(directory: Any) -> Any:
        calls.append(str(directory))
        return original(directory)

    monkeypatch.setattr(lora, "load_adapter_rows", counting)
    ft = SynthRequest(text="ਸਤ", language="pa", system="ft", seed=5)
    base = SynthRequest(text="ਸਤ", language="pa", system="base", seed=5)
    _consume(synth, ft)
    _consume(synth, base)
    _consume(synth, ft)
    assert len(calls) == 1


def test_voice_registry_is_loaded_once_per_synthesizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synth, _, _ = make_synth(tmp_path)
    calls: list[int] = []
    original = voices_mod.load_registry

    def counting(path: Any = None) -> Any:
        calls.append(1)
        return original(path)

    monkeypatch.setattr(voices_mod, "load_registry", counting)
    req = SynthRequest(text="ਸਤ", language="pa", system="ft", seed=6)
    _consume(synth, req)
    _consume(synth, req)
    assert len(calls) == 1
