"""Local scaled adapter directories resolve and evaluate without touching shipped adapters."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from polyglot_tts.eval.cli import evaluate_language
from polyglot_tts.model.adapters import resolve_adapter_source
from polyglot_tts.schemas import EvalSummary
from tests.eval.test_eval_adapter import PA_ITEMS, stub_chatterbox_eval


def write_scaled_adapter(root: Path, name: str = "pa-10h") -> Path:
    adapter = root / "scale" / name
    (adapter / "lora").mkdir(parents=True)
    (adapter / "lora" / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter / "lora" / "adapter_model.safetensors").write_bytes(b"lora")
    (adapter / "text_rows.safetensors").write_bytes(b"rows")
    (adapter / "meta.json").write_text(json.dumps({"steps": 432}), encoding="utf-8")
    return adapter


def test_scaled_adapter_path_resolves_for_its_language(tmp_path: Path) -> None:
    adapter = write_scaled_adapter(tmp_path / "artifacts" / "adapters")
    location = resolve_adapter_source(adapter, language="pa")
    assert location.language_dir == adapter
    assert location.root == adapter.parent
    with pytest.raises(FileNotFoundError):
        resolve_adapter_source(adapter, language="uk")


def test_evaluate_language_accepts_scaled_adapter_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = write_scaled_adapter(tmp_path / "artifacts" / "adapters")
    stub_chatterbox_eval(monkeypatch)
    out = tmp_path / "pa.json"
    code = evaluate_language(
        lang="pa",
        systems="base,ft",
        asr="recorded",
        items=PA_ITEMS,
        out=out,
        engine="chatterbox",
        adapter=str(adapter),
        audio_root=tmp_path / "audio",
    )
    assert code == 0
    summary = EvalSummary.model_validate_json(out.read_text(encoding="utf-8"))
    assert summary.adapter.path == str(adapter)
    assert summary.adapter.steps == 432
