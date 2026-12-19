"""Adapters must match the loaded tokenizer hash and base revision."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from polyglot_tts.model import tokenizer_ext
from polyglot_tts.types import SynthRequest
from tests.model.test_synth import make_synth


def _tamper_meta(path: Path, **changes: object) -> None:
    meta_path = path / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.update(changes)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")


def test_tampered_tokenizer_hash_raises_before_injecting(tmp_path: Path) -> None:
    synth, _, _ = make_synth(tmp_path)
    _tamper_meta(tmp_path / "adapters" / "pa", tokenizer_sha256="0" * 64)
    req = SynthRequest(text="ਸਤ", language="pa", system="ft", seed=1)

    with pytest.raises(ValueError, match="tokenizer_sha256"):
        synth.synthesize(req)

    assert synth._active_language is None
    assert synth._injected == []
    assert "pa" not in getattr(synth.t3.tfmr, "peft_config", {})


def test_mismatched_base_revision_raises(tmp_path: Path) -> None:
    synth, _, _ = make_synth(tmp_path, base_revision="rev1")
    added = json.loads(
        (tmp_path / "assets" / tokenizer_ext.ADDED_TOKENS_FILE).read_text(encoding="utf-8")
    )
    assert added["base_revision"] == "rev1"
    _tamper_meta(tmp_path / "adapters" / "pa", base_revision="rev2")
    req = SynthRequest(text="ਸਤ", language="pa", system="ft", seed=1)

    with pytest.raises(ValueError, match="base_revision"):
        synth.synthesize(req)
    assert synth._injected == []
    assert synth._active_language is None
