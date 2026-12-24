"""The real-engine seam: `ptl eval --engine chatterbox` on the fixture items.

A base-only run (no `ft` system, no adapter on disk) must load the pinned V3
model through `ChatterboxSynth.from_config` and score with the real ASR and
scorer stack. The weights load from the HF cache, so this test is marked
`model` and never runs in CI.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from polyglot_tts.audio import load_audio
from polyglot_tts.eval import cli as eval_cli
from polyglot_tts.eval.cli import app as eval_app
from polyglot_tts.eval.runner import repetition_audio_root
from polyglot_tts.schemas import EvalSummary

PA_ITEMS = Path("tests/fixtures/fleurs_mini/pa/eval.jsonl")


@pytest.mark.model
def test_chatterbox_base_only_eval_writes_a_valid_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_adapters = tmp_path / "adapters"
    empty_adapters.mkdir()
    monkeypatch.setattr(eval_cli, "DEFAULT_ADAPTERS_DIR", empty_adapters)
    out = tmp_path / "pa.json"
    result = CliRunner().invoke(
        eval_app,
        [
            "--lang",
            "pa",
            "--engine",
            "chatterbox",
            "--systems",
            "gt,base",
            "--asr",
            "mlx",
            "--items",
            str(PA_ITEMS),
            "--out",
            str(out),
            "--audio-root",
            str(tmp_path / "audio"),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    summary = EvalSummary.model_validate_json(out.read_text(encoding="utf-8"))
    assert summary.lang == "pa"
    assert summary.n_utts == 4
    assert set(summary.systems) == {"gt", "base"}
    assert summary.asr.backend == "mlx"
    assert summary.asr.language_forced == "pa"
    assert summary.adapter.sha256 == "n/a"
    assert 0.0 <= summary.systems["gt"].cer <= 1.0
    assert 0.0 <= summary.systems["base"].cer <= 1.0
    assert summary.systems["gt"].sim_wavlm is None
    assert summary.systems["base"].sim_wavlm is not None
    assert summary.systems["base"].sim_ecapa is not None
    assert summary.systems["base"].utmos is not None

    assert summary.decoder in ("mlx", "torch")

    audio_root = repetition_audio_root(tmp_path / "audio", summary.repetition_stop)
    wavs = sorted((audio_root / "pa" / "base").glob("*.wav"))
    assert len(wavs) == summary.n_utts
    for wav in wavs:
        assert load_audio(wav).sample_rate == 24000
