"""`--adapter` option on eval commands, local and HF adapter sources."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from polyglot_tts.eval import cli as eval_cli
from polyglot_tts.eval.cli import build_synthesizer_factory, evaluate_language
from polyglot_tts.eval.runner import ScorerSet
from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.schemas import EvalSummary
from tests.fixtures.synth import sine

PA_ITEMS = Path("tests/fixtures/fleurs_mini/pa/eval.jsonl")
runner = CliRunner()


def write_adapter(root: Path, lang: str = "pa", *, steps: int = 432) -> Path:
    language_dir = root / lang
    (language_dir / "lora").mkdir(parents=True)
    (language_dir / "lora" / "adapter_config.json").write_text("{}", encoding="utf-8")
    (language_dir / "lora" / "adapter_model.safetensors").write_bytes(b"lora")
    (language_dir / "text_rows.safetensors").write_bytes(b"rows")
    (language_dir / "meta.json").write_text(json.dumps({"steps": steps}), encoding="utf-8")
    return root


def stub_chatterbox_eval(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []

    def fake_factory(
        engine: str,
        *,
        model_config_path: Path,
        adapter: str | None = None,
        repetition_stop: int | str | None = None,
        spell_out_numbers: bool | None = None,
    ) -> object:
        del repetition_stop, spell_out_numbers
        calls.append(
            {
                "engine": engine,
                "model_config_path": model_config_path,
                "adapter": adapter,
            }
        )
        return lambda: FakeSynthesizer()

    def fake_scorers(backend: object, engine: str, eval_config: object) -> ScorerSet:
        del engine, eval_config
        return ScorerSet(asr=backend)  # type: ignore[arg-type]

    monkeypatch.setattr(eval_cli, "build_synthesizer_factory", fake_factory)
    monkeypatch.setattr(eval_cli, "build_scorer_set", fake_scorers)
    monkeypatch.setattr(
        eval_cli,
        "resolve_anchor",
        lambda **kwargs: sine(440.0, 0.2, sample_rate=24000),
    )
    return calls


def test_build_synthesizer_factory_passes_adapter_dir_when_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, object]] = []

    class StubChatterboxSynth:
        @classmethod
        def from_config(cls, **kwargs: object) -> StubChatterboxSynth:
            calls.append(kwargs)
            return cls()

    monkeypatch.setattr("polyglot_tts.model.synth.ChatterboxSynth", StubChatterboxSynth)
    model_config = tmp_path / "model.yaml"
    factory = build_synthesizer_factory("chatterbox", model_config_path=model_config)
    assert isinstance(factory(), StubChatterboxSynth)
    assert calls == [{"model_config_path": model_config}]

    calls.clear()
    factory = build_synthesizer_factory(
        "chatterbox",
        model_config_path=model_config,
        adapter="hf://alice/repo/pa@rev1",
    )
    assert isinstance(factory(), StubChatterboxSynth)
    assert calls == [{"model_config_path": model_config, "adapter_dir": "hf://alice/repo/pa@rev1"}]


def test_evaluate_language_local_adapter_root_and_language_dir_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapters = write_adapter(tmp_path / "adapters", "pa", steps=432)
    calls = stub_chatterbox_eval(monkeypatch)
    for index, adapter in enumerate((str(adapters), str(adapters / "pa"))):
        out = tmp_path / f"pa-{index}.json"
        code = evaluate_language(
            lang="pa",
            systems="base,ft",
            asr="recorded",
            items=PA_ITEMS,
            out=out,
            engine="chatterbox",
            adapter=adapter,
            audio_root=tmp_path / f"audio-{index}",
        )
        assert code == 0
        summary = EvalSummary.model_validate_json(out.read_text(encoding="utf-8"))
        assert summary.adapter.path == str(adapters / "pa")
        assert summary.adapter.steps == 432
        assert summary.adapter.sha256 != "fixture"
    assert [call["adapter"] for call in calls] == [str(adapters), str(adapters / "pa")]


def test_evaluate_language_hf_adapter_uses_stubbed_resolver_and_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = tmp_path / "snapshot"
    write_adapter(snapshot, "pa", steps=99)
    resolved: list[tuple[str, str | None]] = []

    def fake_resolve(source: str, *, language: str | None = None) -> SimpleNamespace:
        resolved.append((source, language))
        return SimpleNamespace(root=snapshot)

    calls = stub_chatterbox_eval(monkeypatch)
    monkeypatch.setattr(eval_cli, "resolve_adapter_source", fake_resolve, raising=False)
    out = tmp_path / "pa.json"
    source = "hf://alice/polyglot-tts-lab-adapters/pa@rev1"
    code = evaluate_language(
        lang="pa",
        systems="base",
        asr="recorded",
        items=PA_ITEMS,
        out=out,
        engine="chatterbox",
        adapter=source,
        audio_root=tmp_path / "audio",
    )
    assert code == 0
    assert resolved == [(source, "pa")]
    assert calls[0]["adapter"] == source
    summary = EvalSummary.model_validate_json(out.read_text(encoding="utf-8"))
    assert summary.adapter.path == str(snapshot / "pa")
    assert summary.adapter.steps == 99


def test_cli_adapter_option_for_eval_and_codeswitch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapters = write_adapter(tmp_path / "adapters", "pa", steps=77)
    help_result = runner.invoke(eval_cli.app, ["--help"])
    plain = re.sub(r"\x1b\[[0-9;]*m", "", help_result.output)
    assert "--adapter" in plain

    out = tmp_path / "pa.json"
    result = runner.invoke(
        eval_cli.app,
        [
            "--lang",
            "pa",
            "--systems",
            "base",
            "--engine",
            "fake",
            "--asr",
            "recorded",
            "--items",
            str(PA_ITEMS),
            "--out",
            str(out),
            "--audio-root",
            str(tmp_path / "audio"),
            "--adapter",
            str(adapters),
        ],
    )
    assert result.exit_code == 0, result.output
    summary = EvalSummary.model_validate_json(out.read_text(encoding="utf-8"))
    assert summary.adapter.path == str(adapters / "pa")

    set_path = tmp_path / "pa-cs.jsonl"
    row = {
        "utt_id": "cs_pa_0001",
        "text": 'ਮੈਨੂੰ ਸੱਤ ਵਜੇ ਦਾ <en alt="ਅਲਾਰਮ">alarm</en> ਲਾਓ।',
        "status": "reviewed",
        "reviewer": "tester",
        "licence": "CC-BY-4.0",
    }
    set_path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    recorded = tmp_path / "recorded.json"
    recorded.write_text(
        json.dumps(
            {
                "backend": "recorded",
                "model": "synthetic",
                "language_forced": True,
                "entries": {
                    "base/cs_pa_0001": {
                        "language": "pa",
                        "text": "ਮੈਨੂੰ ਸੱਤ ਵਜੇ ਦਾ ਅਲਾਰਮ ਲਾਓ।",
                    }
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    cs_out = tmp_path / "cs-pa.json"
    result = runner.invoke(
        eval_cli.app,
        [
            "--set",
            "codeswitch",
            "--lang",
            "pa",
            "--systems",
            "base",
            "--engine",
            "fake",
            "--asr",
            "recorded",
            "--recorded-asr",
            str(recorded),
            "--items",
            str(set_path),
            "--out",
            str(cs_out),
            "--audio-root",
            str(tmp_path / "cs-audio"),
            "--adapter",
            str(adapters),
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(cs_out.read_text(encoding="utf-8"))
    assert payload["adapter"]["path"] == str(adapters / "pa")
