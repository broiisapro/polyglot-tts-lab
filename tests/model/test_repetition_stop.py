"""Configurable repetition-stop rules for the alignment analyzer."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from polyglot_tts.config import DEFAULT_REPETITION_STOP, ModelConfig, load_model_config
from polyglot_tts.model import generate
from polyglot_tts.model.alignment import GuardedAlignmentStreamAnalyzer, new_unhooked_analyzer
from polyglot_tts.model.batch import BatchedDecoder
from polyglot_tts.model.repetition import (
    RepetitionStopRule,
    normalize_repetition_stop,
    parse_repetition_stop,
)
from polyglot_tts.schemas import BenchReport, EvalSummary
from polyglot_tts.types import SynthRequest
from tests.model.test_early_repetition_eos import (
    ScriptedSpeechHead,
    _make_multilingual_synth,
)


@pytest.fixture(autouse=True)
def _argmax_multinomial(monkeypatch: pytest.MonkeyPatch) -> None:
    def argmax_multinomial(
        probs: torch.Tensor,
        num_samples: int = 1,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        del num_samples, generator
        return probs.argmax(dim=-1, keepdim=True)

    monkeypatch.setattr(torch, "multinomial", argmax_multinomial)


def test_parse_repetition_stop_rules_and_canonical_values() -> None:
    assert DEFAULT_REPETITION_STOP == 3
    assert parse_repetition_stop(None) == RepetitionStopRule(repeats=3)
    assert parse_repetition_stop("default") == RepetitionStopRule(repeats=3)
    assert parse_repetition_stop("upstream") == RepetitionStopRule(repeats=2)
    assert parse_repetition_stop(2).canonical() == 2
    assert parse_repetition_stop(3).canonical() == 3
    assert parse_repetition_stop("4") == RepetitionStopRule(repeats=4)
    assert parse_repetition_stop("aligned80").canonical() == "aligned80"
    assert parse_repetition_stop("align:80%") == RepetitionStopRule(
        repeats=2, alignment_fraction=0.8
    )
    assert parse_repetition_stop("3@aligned80").canonical() == "3@aligned80"
    assert normalize_repetition_stop("after75") == "aligned75"
    for invalid in (1, 0, -2, True, "one", "aligned", "aligned0", "aligned101", "1@80", "3@"):
        with pytest.raises(ValueError, match="repetition_stop"):
            parse_repetition_stop(invalid)


def test_repetition_rule_repeat_and_alignment_helpers() -> None:
    assert RepetitionStopRule(3).is_repeat([6561, 10, 10]) is False
    assert RepetitionStopRule(3).is_repeat([6561, 10, 10, 10]) is True
    rule = RepetitionStopRule(repeats=2, alignment_fraction=0.8)
    assert rule.alignment_allowed(7, 10) is False
    assert rule.alignment_allowed(8, 10) is True


def test_model_config_repetition_stop_default_override_and_validation() -> None:
    assert ModelConfig(files=["x"]).repetition_stop == 3
    assert ModelConfig(files=["x"], repetition_stop=2).repetition_stop == 2
    assert ModelConfig(files=["x"], repetition_stop="aligned80").repetition_stop == "aligned80"
    with pytest.raises(ValidationError):
        ModelConfig(files=["x"], repetition_stop="nonsense")


@pytest.mark.parametrize("config", ["configs/model.yaml", "space/configs/model.yaml"])
def test_the_shipped_settings_use_the_default(config: str) -> None:
    """Server, `ptl say`, evaluation, site audio and demo all read one of these."""
    path = Path(__file__).resolve().parents[2] / config
    assert load_model_config(path).repetition_stop == DEFAULT_REPETITION_STOP


def test_results_without_a_recorded_rule_were_made_with_the_upstream_one() -> None:
    """Older files lack the field; a new default must not relabel them."""
    assert EvalSummary.model_fields["repetition_stop"].default == 2
    assert BenchReport.model_fields["repetition_stop"].default == 2


def _scripted_plan() -> tuple[list[int], list[int], list[int]]:
    warmup = [100 + index for index in range(15)]
    # token15 == token16 == token17: two repeats are allowed by rule 3,
    # three consecutive repeats trigger the configured stop.
    plan = warmup + [warmup[-1], warmup[-1], 115, 116, 117, 118]
    return warmup, plan, warmup + [warmup[-1], warmup[-1]]


@pytest.mark.parametrize("path", ["offline", "stream", "batch", "generate"])
@pytest.mark.parametrize("system", ["base", "ft"])
@pytest.mark.parametrize("rule", [None, 3])
def test_three_consecutive_repeat_rule_allows_second_repeat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path: Literal["offline", "stream", "batch", "generate"],
    system: Literal["base", "ft"],
    rule: int | None,
) -> None:
    _, plan, expected = _scripted_plan()
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 30)
    synth = _make_multilingual_synth(tmp_path, repetition_stop=rule)
    assert synth.repetition_stop == 3
    synth.t3.speech_head = ScriptedSpeechHead(plan)
    req = SynthRequest(text="ਸਤ ਸ੍ਰੀ", language="pa", system=system, seed=1)
    if path == "offline":
        spoken: list[list[int]] = []

        def vocode(s3gen: Any, tokens: torch.Tensor, ref: Any) -> Any:
            del s3gen, ref
            spoken.append(tokens.tolist())
            return np.zeros(2400, dtype=np.float32)

        monkeypatch.setattr(generate, "vocode_speech_tokens", vocode)
        synth.synthesize(req)
        assert spoken == [expected]
    elif path == "generate":  # The sample clips written during training.
        text_tokens = synth._text_tokens(req)
        cond = synth._fresh_cond(synth._bundle.conds.t3)
        tokens = generate.generate_speech_tokens(
            synth.t3,
            text_tokens,
            cond,
            seed=1,
            greedy=True,
            repetition_stop=rule,
        )
        assert tokens.tolist() == expected
    elif path == "stream":
        stream = synth.stream(req, first_chunk_tokens=5, chunk_tokens=5)
        list(stream)
        assert [int(token) for token in cast(Any, stream)._tokens] == expected
    else:
        decoder = BatchedDecoder(synth, [req], max_new_tokens=30)
        assert decoder.decode_all() == [expected]


def test_the_upstream_rule_can_still_be_chosen(tmp_path: Path) -> None:
    warmup, plan, _ = _scripted_plan()
    synth = _make_multilingual_synth(tmp_path, repetition_stop=2)
    assert synth.repetition_stop == 2
    synth.t3.speech_head = ScriptedSpeechHead(plan)
    req = SynthRequest(text="ਸਤ ਸ੍ਰੀ", language="pa", system="ft", seed=1)
    stream = synth.stream(req, first_chunk_tokens=5, chunk_tokens=5)
    list(stream)
    assert [int(token) for token in cast(Any, stream)._tokens] == warmup + [warmup[-1]]


def test_aligned80_stop_ignores_repetition_before_80_percent_and_logs_position(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from chatterbox.models.t3.inference.alignment_stream_analyzer import (
        AlignmentStreamAnalyzer,
    )

    def fake_base_step(self: Any, logits: torch.Tensor, next_token: Any = None) -> torch.Tensor:
        del next_token
        self.curr_frame_pos += 1
        return logits

    monkeypatch.setattr(AlignmentStreamAnalyzer, "step", fake_base_step)
    analyzer = new_unhooked_analyzer((0, 10), eos_idx=2, repetition_stop="aligned80")
    tokens = [6561] + [100 + index for index in range(15)] + [114, 114]
    logits = torch.zeros((1, 8), dtype=torch.float32)
    for token in tokens[:-2]:
        analyzer.step(logits, next_token=token)
    assert analyzer.curr_frame_pos == 16
    analyzer.text_position = 7  # 70% of 10 text tokens
    with caplog.at_level(logging.WARNING, logger="polyglot_tts.model.alignment"):
        allowed_early = analyzer.step(logits, next_token=114)
    assert torch.equal(allowed_early, logits)
    assert not [record for record in caplog.records if "forcing EOS" in record.getMessage()]

    analyzer.text_position = 8  # exactly 80%
    with caplog.at_level(logging.WARNING, logger="polyglot_tts.model.alignment"):
        forced = analyzer.step(logits, next_token=114)
    assert forced.shape == logits.shape
    assert float(forced[..., 2]) > 0
    assert float(forced[..., 0]) < 0
    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "token_repetition=True" in message
        and "speech_tokens=17" in message
        and "text_position=8/10" in message
        and "alignment=80.0%" in message
        and "repetition_stop=aligned80" in message
        for message in messages
    )


def test_guarded_analyzer_constructed_with_rule_keyword() -> None:
    analyzer = new_unhooked_analyzer((0, 10), eos_idx=2, repetition_stop=4)
    assert isinstance(analyzer, GuardedAlignmentStreamAnalyzer)
    assert analyzer.repetition_rule.repeats == 4
