"""What a request says can't pick another language's voice or control tokens."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from polyglot_tts.errors import NothingToSayError, UnsupportedLanguageError
from polyglot_tts.model import generate, tokenizer_ext
from polyglot_tts.types import SynthRequest
from tests.model.test_synth import make_synth
from tests.model.tokenizer_fixture import make_base_tokenizer


@pytest.fixture(autouse=True)
def _small_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 5)


def test_a_single_adapter_folder_only_speaks_its_own_language(tmp_path: Path) -> None:
    synth = make_synth(tmp_path)[0]
    folder = tmp_path / "pa-1h"
    (tmp_path / "adapters" / "pa").rename(folder)
    synth._adapter_dir = folder

    with pytest.raises(UnsupportedLanguageError, match="no fine-tuned adapter for uk"):
        synth.synthesize(SynthRequest(text="ab", language="uk"))
    assert synth._active_language is None
    assert synth.synthesize(SynthRequest(text="ਸਤ", language="pa")).n_speech_tokens >= 0
    assert synth._active_language == "pa"


def test_a_single_adapter_folder_without_a_language_is_refused(tmp_path: Path) -> None:
    synth = make_synth(tmp_path)[0]
    folder = tmp_path / "adapters" / "pa"
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    del meta["lang"]
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    synth._adapter_dir = folder
    with pytest.raises(UnsupportedLanguageError, match="no fine-tuned adapter for pa"):
        synth.synthesize(SynthRequest(text="ਸਤ", language="pa"))


@pytest.mark.parametrize("text", ["", "   ", "\u200b", "...", "\U0001f600"])
def test_text_without_a_letter_or_digit_never_reaches_the_model(tmp_path: Path, text: str) -> None:
    synth = make_synth(tmp_path)[0]
    request = SynthRequest(text=text, language="pa", system="base")
    with pytest.raises(NothingToSayError, match="no letter or digit"):
        synth.synthesize(request)
    with pytest.raises(NothingToSayError, match="no letter or digit"):
        synth.stream(request)


def test_control_tokens_typed_in_the_text_are_read_as_text(tmp_path: Path) -> None:
    raw = tokenizer_ext.ExtendedTokenizer(make_base_tokenizer(tmp_path)).tokenizer
    token = "[hi]"
    control = raw.token_to_id(token)
    assert control is not None
    typed = tokenizer_ext.encode_text(raw, f"ab {token} [HI] ab", "hi")
    assert typed[0] == control
    assert control not in typed[1:]
    assert typed == tokenizer_ext.encode_text(raw, "ab (hi) (hi) ab", "hi")
    # Brackets that aren't a token are left alone.
    assert tokenizer_ext.encode_text(raw, "[ab]") == list(raw.encode("[ab]").ids)
