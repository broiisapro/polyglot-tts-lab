"""Tests for `ptl eval` wiring, config loading and the D-46 fixture results."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from polyglot_tts.config import LANGUAGES, load_eval_config, load_language_configs
from polyglot_tts.eval.cli import (
    DEFAULT_RECORDED_ASR,
    build_adapter_info,
    build_synthesizer_factory,
    evaluate_language,
    parse_systems,
)
from polyglot_tts.eval.cli import (
    app as eval_app,
)
from polyglot_tts.schemas import BenchReport, EvalSummary

PA_ITEMS = Path("tests/fixtures/fleurs_mini/pa/eval.jsonl")
FIXTURE_RESULTS = Path("tests/fixtures/results")


def test_eval_config_matches_the_locked_settings() -> None:
    config = load_eval_config("configs/eval.yaml")
    assert config.subset_size == 100
    assert config.seed == 1337
    assert config.systems == ["gt", "base", "ft"]
    assert config.asr.backend == "mlx"
    assert config.asr.model == "mlx-community/whisper-large-v3-mlx"
    assert config.asr.revision == "49e6aa286ad60c14352c404340ded53710378a11"
    assert config.scorers.sim_wavlm == "microsoft/wavlm-base-plus-sv"
    assert config.scorers.sim_ecapa == "speechbrain/spkrec-ecapa-voxceleb"
    assert config.scorers.utmos == "tarepan/SpeechMOS:v1.2.0"
    assert config.bootstrap.n_resamples == 1000
    assert config.bootstrap.seed == 1337


def test_parse_systems() -> None:
    assert parse_systems("gt,base,ft") == ["gt", "base", "ft"]
    assert parse_systems("ft") == ["ft"]
    with pytest.raises(ValueError):
        parse_systems("gt,banana")
    with pytest.raises(ValueError):
        parse_systems(",")


def test_chatterbox_factory_builds_through_from_config(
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


def test_adapter_info_is_optional_for_base_only_runs(tmp_path: Path) -> None:
    language = load_language_configs("configs/languages")["pa"]
    missing = tmp_path / "adapters"
    info = build_adapter_info(language, "chatterbox", missing, needs_metadata=False)
    assert info.sha256 == "n/a"
    assert info.steps == 0
    assert info.path == str(missing / "pa")
    with pytest.raises(FileNotFoundError):
        build_adapter_info(language, "chatterbox", missing)


def test_evaluate_language_with_fake_engine_and_recorded_asr(tmp_path: Path) -> None:
    out = tmp_path / "pa.json"
    code = evaluate_language(
        lang="pa",
        systems="gt,base,ft",
        asr="recorded",
        items=PA_ITEMS,
        out=out,
        engine="fake",
        recorded_asr=DEFAULT_RECORDED_ASR,
        audio_root=tmp_path / "audio",
    )
    assert code == 0
    summary = EvalSummary.model_validate_json(out.read_text(encoding="utf-8"))
    assert summary.lang == "pa"
    assert summary.n_utts == 4
    assert summary.asr.backend == "recorded"
    assert summary.asr.language_forced == "pa"
    assert summary.voice_id == "default"
    assert summary.adapter.sha256 == "fixture"
    assert summary.git_sha not in ("", "unknown")
    assert set(summary.systems) == {"gt", "base", "ft"}
    assert summary.systems["ft"].cer < summary.systems["base"].cer
    assert summary.systems["gt"].sim_wavlm is None
    assert summary.systems["ft"].sim_wavlm is None
    assert summary.systems["ft"].utmos is None

    utts = tmp_path / "pa.utts.jsonl"
    rows = [json.loads(line) for line in utts.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 12
    assert {row["system"] for row in rows} == {"gt", "base", "ft"}


def test_eval_cli_runner(tmp_path: Path) -> None:
    out = tmp_path / "pa.json"
    result = CliRunner().invoke(
        eval_app,
        [
            "--lang",
            "pa",
            "--systems",
            "base,ft",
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
        ],
    )
    assert result.exit_code == 0, result.output
    assert "EVAL pa" in result.output
    summary = EvalSummary.model_validate_json(out.read_text(encoding="utf-8"))
    assert set(summary.systems) == {"base", "ft"}


def test_eval_cli_rejects_bad_arguments(tmp_path: Path) -> None:
    assert evaluate_language(lang="zz", systems="gt") == 2
    assert evaluate_language(lang="pa", systems="banana") == 2
    assert evaluate_language(lang="pa", systems="gt", items=tmp_path / "missing.jsonl") == 2
    assert evaluate_language(lang="pa", systems="gt", engine="nope") == 2

    result = CliRunner().invoke(eval_app, [])
    assert result.exit_code == 2
    assert "--lang" in result.output


def test_fixture_results_validate_against_the_schemas() -> None:
    for lang in LANGUAGES:
        path = FIXTURE_RESULTS / "eval" / f"{lang}.json"
        summary = EvalSummary.model_validate_json(path.read_text(encoding="utf-8"))
        assert summary.lang == lang
        assert summary.git_sha == "fixture"
        assert summary.n_utts == 100
        assert summary.adapter.sha256 == "fixture"
        assert set(summary.systems) == {"gt", "base", "ft"}
        assert summary.systems["ft"].cer < summary.systems["base"].cer
        assert summary.systems["ft"].cer > summary.systems["gt"].cer
    bench = BenchReport.model_validate_json(
        (FIXTURE_RESULTS / "bench" / "apple-m5.json").read_text(encoding="utf-8")
    )
    assert bench.chip == "Apple M5"
    assert [level.concurrency for level in bench.levels] == [1, 4, 16]
    assert bench.git_sha == "fixture"
