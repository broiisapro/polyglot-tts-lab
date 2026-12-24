"""The stage profile accounts for a stream and leaves nothing behind."""

from __future__ import annotations

from pathlib import Path

import pytest

from polyglot_tts.model import decode, generate, mlx_backbone
from polyglot_tts.model.profile import profile
from polyglot_tts.types import SynthRequest
from tests.model.test_early_repetition_eos import _make_multilingual_synth


def test_profile_times_every_stage_and_restores_the_synthesizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 40)
    synth = _make_multilingual_synth(tmp_path)
    owners = (synth, synth.s3gen, decode.TorchBackbone, mlx_backbone.MlxBackbone)
    before = [dict(vars(owner)) for owner in owners]

    result = profile(synth, SynthRequest(text="ਸਤ ਸ੍ਰੀ", language="pa", seed=1))

    tokens = result["speed"]["speech_tokens"]
    stages = result["stages"]
    assert tokens > 0 and result["timed"]["speech_tokens"] == tokens
    assert stages["prompt"]["calls"] == 1
    assert stages["transformer step"]["calls"] in (tokens - 1, tokens)
    assert stages["sampling and alignment"]["calls"] in (tokens, tokens + 1)
    assert {"text and voice", "vocoder", "watermark"} <= set(stages)
    assert sum(stage["total_s"] for stage in stages.values()) <= result["timed"]["total_s"]
    for owner, attributes in zip(owners, before, strict=True):
        assert vars(owner).keys() == attributes.keys()
        assert vars(owner).get("step") is attributes.get("step")
    assert "_watermark" not in vars(synth)
