"""The synthesiser spells numbers out when it's asked to, on every path."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from polyglot_tts.config import ModelConfig, load_model_config
from polyglot_tts.errors import TextTooLongError
from polyglot_tts.model import generate
from polyglot_tts.schemas import EvalSummary
from polyglot_tts.types import SynthRequest
from tests.model.test_synth import make_synth

DIGITS = "5 ਗੀਤ"
WORDS = "ਪੰਜ ਗੀਤ"


@pytest.fixture
def encoded(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The texts that reach the tokenizer."""
    seen: list[str] = []
    encode = generate.text_tokens_for_inference

    def record(raw: Any, text: str, *args: Any, **kwargs: Any) -> Any:
        seen.append(text)
        return encode(raw, text, *args, **kwargs)

    monkeypatch.setattr(generate, "text_tokens_for_inference", record)
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 8)
    return seen


def test_it_is_off_unless_the_settings_turn_it_on() -> None:
    assert ModelConfig(files=[]).spell_out_numbers is False
    assert load_model_config(Path("configs/model.yaml")).spell_out_numbers is False
    assert ModelConfig(files=[], spell_out_numbers=True).spell_out_numbers is True


def test_an_evaluation_without_a_note_of_it_was_made_without_it() -> None:
    assert EvalSummary.model_fields["spell_out_numbers"].default is False


@pytest.mark.parametrize("system", ["base", "ft"])
@pytest.mark.parametrize("stream", [False, True])
def test_numbers_reach_the_tokenizer_as_words(
    tmp_path: Path, encoded: list[str], system: Any, stream: bool
) -> None:
    synth, _, _ = make_synth(tmp_path)
    request = SynthRequest(text=DIGITS, language="pa", system=system)

    def speak() -> None:
        if stream:
            list(synth.stream(request))
        else:
            synth.synthesize(request)

    assert synth.spell_out_numbers is False
    speak()
    synth.spell_out_numbers = True
    speak()
    assert encoded == [DIGITS, WORDS]


def test_text_that_grows_too_long_is_refused(tmp_path: Path, encoded: list[str]) -> None:
    synth, _, _ = make_synth(tmp_path)
    synth.spell_out_numbers = True
    with pytest.raises(TextTooLongError, match="numbers written as words"):
        synth.synthesize(SynthRequest(text="7" * 400, language="pa", system="base"))
    assert encoded == []
