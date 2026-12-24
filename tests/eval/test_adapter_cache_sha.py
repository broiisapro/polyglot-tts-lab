"""Default ft audio cache is keyed by the resolved adapter's sha256."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from polyglot_tts.eval import cli as eval_cli
from polyglot_tts.eval.cli import evaluate_language
from polyglot_tts.eval.runner import repetition_audio_root
from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.schemas import EvalSummary

REPO_ROOT = Path(__file__).resolve().parents[2]
PA_ITEMS = REPO_ROOT / "tests/fixtures/fleurs_mini/pa/eval.jsonl"
RECORDED = REPO_ROOT / "tests/fixtures/recorded_asr"


def write_default_adapter(root: Path, *, tag: str) -> Path:
    path = root / "pa"
    (path / "lora").mkdir(parents=True, exist_ok=True)
    (path / "lora" / "adapter_config.json").write_text("{}", encoding="utf-8")
    (path / "lora" / "adapter_model.safetensors").write_bytes(tag.encode())
    (path / "text_rows.safetensors").write_bytes(b"rows")
    (path / "meta.json").write_text(json.dumps({"steps": 100, "tag": tag}), encoding="utf-8")
    return root


def test_retrained_default_adapter_resynthesises_ft_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    adapters = write_default_adapter(tmp_path / "artifacts" / "adapters", tag="v1")
    audio_root = tmp_path / "audio"
    monkeypatch.chdir(tmp_path)
    synths: list[FakeSynthesizer] = []

    def recording_factory(
        engine: str,
        *,
        model_config_path: Path,
        adapter: str | None = None,
        repetition_stop: int | str | None = None,
        spell_out_numbers: bool | None = None,
    ) -> object:
        del engine, model_config_path, adapter, repetition_stop, spell_out_numbers
        synth = FakeSynthesizer(record=True)
        synths.append(synth)
        return lambda: synth

    monkeypatch.setattr(eval_cli, "build_synthesizer_factory", recording_factory)
    first_out = tmp_path / "first.json"
    assert (
        evaluate_language(
            lang="pa",
            systems="base,ft",
            asr="recorded",
            recorded_asr=RECORDED,
            items=PA_ITEMS,
            out=first_out,
            engine="fake",
            audio_root=audio_root,
        )
        == 0
    )
    first = EvalSummary.model_validate_json(first_out.read_text(encoding="utf-8"))
    first_requests = len(synths[0].requests)
    assert first_requests == 2 * 4

    write_default_adapter(adapters, tag="v2-retrained")
    second_out = tmp_path / "second.json"
    assert (
        evaluate_language(
            lang="pa",
            systems="base,ft",
            asr="recorded",
            recorded_asr=RECORDED,
            items=PA_ITEMS,
            out=second_out,
            engine="fake",
            audio_root=audio_root,
        )
        == 0
    )
    second = EvalSummary.model_validate_json(second_out.read_text(encoding="utf-8"))
    assert second.adapter.sha256 != first.adapter.sha256
    assert len(synths[1].requests) == 4
    assert all(request.system == "ft" for request in synths[1].requests)
    assert (repetition_audio_root(audio_root, second.repetition_stop) / "adapters").is_dir()

    # Same adapter rerun keeps reusing its keyed cache.
    third_out = tmp_path / "third.json"
    assert (
        evaluate_language(
            lang="pa",
            systems="base,ft",
            asr="recorded",
            recorded_asr=RECORDED,
            items=PA_ITEMS,
            out=third_out,
            engine="fake",
            audio_root=audio_root,
        )
        == 0
    )
    assert synths[2].requests == []
