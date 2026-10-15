"""Real-model loader test (marked `model`): loads the pinned V3 checkpoint.

Requires the Chatterbox V3 weights in the Hugging Face cache; run with
`uv run pytest -m model tests/model -q`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from polyglot_tts.config import load_model_config
from polyglot_tts.model import loader

pytestmark = pytest.mark.model

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_CONFIG = REPO_ROOT / "configs" / "model.yaml"


def test_load_chatterbox_v3_from_cache() -> None:
    from chatterbox.models.s3gen import S3Gen
    from chatterbox.models.t3 import T3
    from chatterbox.models.tokenizers import MTLTokenizer
    from chatterbox.models.voice_encoder import VoiceEncoder
    from chatterbox.mtl_tts import Conditionals

    config = load_model_config(MODEL_CONFIG)
    bundle = loader.load_chatterbox(config)

    assert isinstance(bundle.t3, T3)
    assert isinstance(bundle.s3gen, S3Gen)
    assert isinstance(bundle.ve, VoiceEncoder)
    assert isinstance(bundle.tokenizer, MTLTokenizer)
    assert isinstance(bundle.conds, Conditionals)
    assert bundle.t3.hp.text_tokens_dict_size == 2454
    assert bundle.tokenizer.tokenizer.get_vocab_size() == 2454
    assert bundle.sample_rate == 24000
    assert bundle.device == loader.select_device(config)
    assert bundle.conds.t3.speaker_emb.shape == (1, 256)
    assert bundle.conds.gen["embedding"].shape == (1, 192)
