"""Tests for `ptl eval` wiring, config loading and the fixture results."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from polyglot_tts.audio import save_wav
from polyglot_tts.config import (
    DEFAULT_REPETITION_STOP,
    LANGUAGES,
    load_eval_config,
    load_language_configs,
)
from polyglot_tts.eval import cli as eval_cli
from polyglot_tts.eval.cli import (
    DEFAULT_RECORDED_ASR,
    build_adapter_info,
    build_synthesizer_factory,
    evaluate_language,
    format_eval_line,
    parse_systems,
)
from polyglot_tts.eval.cli import (
    app as eval_app,
)
from polyglot_tts.eval.runner import (
    ScorerSet,
    UtteranceScore,
    load_eval_items,
    repetition_audio_root,
)
from polyglot_tts.schemas import (
    AdapterInfo,
    AsrInfo,
    BaseModelInfo,
    BenchReport,
    EvalSummary,
    SystemMetrics,
)
from polyglot_tts.types import Audio
from tests.fixtures.synth import sine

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


def test_evaluate_language_with_fake_engine_and_recorded_asr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(eval_cli, "DEFAULT_ADAPTERS_DIR", tmp_path / "adapters")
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


def test_eval_line_reports_short_outputs_and_scorer_counts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    items = load_eval_items(PA_ITEMS)
    audio_root = tmp_path / "audio"
    out_dir = repetition_audio_root(audio_root, DEFAULT_REPETITION_STOP) / "pa" / "base"
    out_dir.mkdir(parents=True)
    save_wav(sine(440.0, 0.3, sample_rate=24000), out_dir / f"{items[0].utt_id}.wav")
    out = tmp_path / "pa.json"

    code = evaluate_language(
        lang="pa",
        systems="gt,base",
        asr="recorded",
        items=PA_ITEMS,
        out=out,
        engine="fake",
        recorded_asr=DEFAULT_RECORDED_ASR,
        audio_root=audio_root,
    )

    assert code == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EVAL")]
    assert len(lines) == 1
    assert "short_outputs=1" in lines[0]
    assert "scorer_errors=0" in lines[0]
    assert "sim_wavlm_excluded=0" in lines[0]


class _AnyAsr:
    name = "fake"
    model = "fake"
    revision = "n/a"

    def transcribe(self, audio: Audio, language: str | None, *, key: str | None = None) -> str:
        return ""


class _AnySpeakerScorer:
    name = "any_speaker"

    def similarity(self, audio: Audio, anchor: Audio) -> float:
        return 0.0


class _AnyUtmos:
    name = "any_utmos"

    def score(self, audio: Audio) -> float:
        return 0.0


def make_summary() -> EvalSummary:
    return EvalSummary(
        lang="pa",
        fleurs_config="pa_in",
        n_utts=3,
        asr=AsrInfo(backend="recorded", model="synthetic", revision="n/a", language_forced="pa"),
        voice_id="default",
        seed_policy="sha256(utt_id)[:8] % 2**31",
        systems={
            "gt": SystemMetrics(cer=0.1, cer_ci95=(0.0, 0.2), wer=0.1),
            "base": SystemMetrics(cer=0.8, cer_ci95=(0.7, 0.9), wer=0.8),
        },
        adapter=AdapterInfo(
            path="artifacts/adapters/pa",
            sha256="fixture",
            steps=0,
            train_hours=3.0,
            train_source="fleurs-train",
        ),
        base_model=BaseModelInfo(repo="ResembleAI/chatterbox", revision="0" * 40, t3="v3"),
        git_sha="fixture",
        created_at="2026-01-01T00:00:00Z",
    )


def test_format_eval_line_counts_excluded_and_failed_rows() -> None:
    rows = [
        UtteranceScore("u1", "pa", "gt", 0.1, 0.2, duration_s=3.0),
        UtteranceScore(
            "u1",
            "pa",
            "base",
            0.5,
            0.6,
            sim_wavlm=0.8,
            sim_ecapa=0.3,
            utmos=2.0,
            duration_s=0.3,
            short_output=True,
        ),
        UtteranceScore("u2", "pa", "base", 1.0, 1.0, duration_s=0.0, short_output=True),
        UtteranceScore(
            "u3",
            "pa",
            "base",
            0.9,
            0.9,
            sim_ecapa=0.4,
            utmos=2.2,
            duration_s=0.05,
            short_output=True,
            scorer_error="sim_wavlm: RuntimeError: boom",
        ),
    ]
    scorers = ScorerSet(
        asr=_AnyAsr(),
        sim_wavlm=_AnySpeakerScorer(),
        sim_ecapa=_AnySpeakerScorer(),
        utmos=_AnyUtmos(),
    )

    line = format_eval_line(make_summary(), rows, scorers)

    assert line == (
        "EVAL pa n_utts=3 gt_cer=0.1000 base_cer=0.8000 short_outputs=3 "
        "sim_wavlm_excluded=2 sim_ecapa_excluded=1 utmos_excluded=1 scorer_errors=1"
    )

    disabled = ScorerSet(asr=_AnyAsr())
    disabled_line = format_eval_line(make_summary(), rows, disabled)
    assert (
        "sim_wavlm_excluded=0 sim_ecapa_excluded=0 utmos_excluded=0 scorer_errors=1"
        in disabled_line
    )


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


def test_eval_cli_seeds_option_and_validation(tmp_path: Path) -> None:
    out = tmp_path / "pa.json"
    fake_path = Path("tests/fixtures/recorded_asr/fake.json")
    payload = json.loads(fake_path.read_text(encoding="utf-8"))
    entries = dict(payload["entries"])
    for key, entry in payload["entries"].items():
        entries[f"{key}.seed1"] = entry
    recorded = tmp_path / "recorded_seeded.json"
    recorded.write_text(
        json.dumps({**payload, "entries": entries}, ensure_ascii=False), encoding="utf-8"
    )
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
            "--recorded-asr",
            str(recorded),
            "--items",
            str(PA_ITEMS),
            "--out",
            str(out),
            "--audio-root",
            str(tmp_path / "audio"),
            "--seeds",
            "2",
        ],
    )
    assert result.exit_code == 0, result.output
    summary = EvalSummary.model_validate_json(out.read_text(encoding="utf-8"))
    assert summary.schema_version == 2
    assert summary.systems["ft"].cer_seed_mean is not None
    assert summary.systems["ft"].cer_seed_std is not None
    assert summary.systems["base"].wer_seed_mean is not None
    utts = [json.loads(line) for line in (tmp_path / "pa.utts.jsonl").read_text().splitlines()]
    assert len(utts) == 2 * 2 * len(load_eval_items(PA_ITEMS))
    assert {row["seed_index"] for row in utts if row["system"] == "base"} == {0, 1}

    assert (
        evaluate_language(
            lang="pa",
            systems="base",
            seeds=0,
            engine="fake",
            asr="recorded",
            items=PA_ITEMS,
            out=tmp_path / "x.json",
            audio_root=tmp_path / "a2",
        )
        == 2
    )
