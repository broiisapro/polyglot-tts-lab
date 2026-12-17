"""Dialogue speaker-consistency metric (FR-2.5, E10)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
import yaml
from typer.testing import CliRunner

from polyglot_tts.audio import save_wav
from polyglot_tts.config import LANGUAGES
from polyglot_tts.eval import cli as eval_cli
from polyglot_tts.eval.cli import app as eval_app
from polyglot_tts.eval.dialogue import (
    ANCHOR_TEXT,
    DialogueResult,
    build_dialogue_similarity,
    run_dialogue_evaluation,
)
from polyglot_tts.eval.report import check_report, render_report, write_report
from polyglot_tts.eval.speaker import cosine_similarity
from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.model.dialogue import render_dialogue
from polyglot_tts.types import Audio, SynthRequest, SynthResult
from tests.fixtures.synth import sine

FIXTURE_RESULTS = Path("tests/fixtures/results")


class DurationEmbeddings:
    """Stub embedding model: a clip embeds to (duration_s, 1)."""

    def embed(self, audio: Audio) -> npt.NDArray[np.float32]:
        return np.array([audio.duration_s, 1.0], dtype=np.float32)

    def similarity(self, first: Audio, second: Audio) -> float:
        return cosine_similarity(self.embed(first), self.embed(second))


class StubDialogueSynth:
    """Constant-tone synthesizer whose duration is proportional to non-space chars."""

    sample_rate = 24000

    def languages(self) -> list[str]:
        return list(LANGUAGES)

    def voices(self) -> list[str]:
        return ["default", "owner"]

    def synthesize(self, req: SynthRequest) -> SynthResult:
        chars = max(1, sum(1 for char in req.text if not char.isspace()))
        n_samples = int(round(chars * 0.02 * self.sample_rate))
        samples = np.full(n_samples, 0.2, dtype=np.float32)
        return SynthResult(
            audio=Audio(samples=samples, sample_rate=self.sample_rate),
            n_speech_tokens=chars,
            compute_s=0.0,
        )


def write_registry(tmp_path: Path) -> Path:
    recording = tmp_path / "owner.wav"
    save_wav(sine(220.0, 0.5, sample_rate=16000), recording)
    registry = {
        "voices": {
            "default": {"source": "bundled", "description": "test default"},
            "owner": {
                "source": "recording",
                "description": "test owner",
                "audio": str(recording),
                "consent": "I consent to the test use of this recording.",
            },
        }
    }
    path = tmp_path / "registry.yaml"
    path.write_text(yaml.safe_dump(registry, allow_unicode=True), encoding="utf-8")
    return path


def write_script(tmp_path: Path, turns: list[dict[str, object]]) -> Path:
    path = tmp_path / "dialogue.yaml"
    path.write_text(
        yaml.safe_dump({"title": "test dialogue", "turns": turns}, allow_unicode=True),
        encoding="utf-8",
    )
    return path


def render_stub_dialogue(tmp_path: Path, turns: list[dict[str, object]]) -> Path:
    registry = write_registry(tmp_path)
    script = write_script(tmp_path, turns)
    manifest = render_dialogue(
        script,
        tmp_path / "dialogue",
        synthesizer=StubDialogueSynth(),
        voices_path=registry,
    )
    return tmp_path / "dialogue" / "manifest.json" if manifest else Path("missing")


def test_dialogue_evaluation_passes_with_stub_embeddings(tmp_path: Path) -> None:
    turns: list[dict[str, object]] = [
        {"voice": "default", "language": "pa", "text": "ਅਅਅਅਅਅਅਅਅਅਅਅ"},
        {"voice": "default", "language": "pa", "text": "ਬਬਬਬਬਬਬਬਬਬਬਬ", "seed": 1338},
        {"voice": "owner", "language": "pa", "text": "ਸਸਸਸਸਸਸਸਸਸਸਸ"},
        {"voice": "owner", "language": "pa", "text": "ਹਹਹਹਹਹਹਹਹਹਹਹ", "seed": 1340},
    ]
    manifest = render_stub_dialogue(tmp_path, turns)
    out = tmp_path / "results" / "dialogue.json"
    embeddings = DurationEmbeddings()
    result = run_dialogue_evaluation(
        manifest,
        similarity=embeddings.similarity,
        synthesizer_factory=StubDialogueSynth,
        anchors_dir=tmp_path / "anchors",
        out=out,
        git_sha="fixture",
        created_at="2026-01-01T00:00:00Z",
    )

    assert result.passed is True
    assert result.threshold_factor == pytest.approx(0.8)
    assert result.min_ratio == pytest.approx(1.0)
    assert result.git_sha == "fixture"
    assert [voice.voice for voice in result.voices] == ["default", "owner"]
    for voice in result.voices:
        assert voice.turns == 2
        assert voice.anchor_self_sim == pytest.approx(1.0)
        assert voice.same_voice_sim == pytest.approx(1.0)
        assert voice.threshold == pytest.approx(0.8)
        assert voice.ratio == pytest.approx(1.0)
        assert voice.passed is True
    restored = DialogueResult.model_validate_json(out.read_text(encoding="utf-8"))
    assert restored == result


def test_dialogue_evaluation_fails_when_turns_of_one_voice_diverge(tmp_path: Path) -> None:
    turns: list[dict[str, object]] = [
        {"voice": "default", "language": "pa", "text": "ਅ"},
        {"voice": "default", "language": "pa", "text": "ਬ" * 80, "seed": 1338},
        {"voice": "owner", "language": "pa", "text": "ਸਸਸਸਸਸਸਸਸਸਸਸ"},
        {"voice": "owner", "language": "pa", "text": "ਹਹਹਹਹਹਹਹਹਹਹਹ", "seed": 1340},
    ]
    manifest = render_stub_dialogue(tmp_path, turns)
    embeddings = DurationEmbeddings()
    result = run_dialogue_evaluation(
        manifest,
        similarity=embeddings.similarity,
        synthesizer_factory=StubDialogueSynth,
        anchors_dir=tmp_path / "anchors",
    )
    assert result.passed is False
    by_voice = {voice.voice: voice for voice in result.voices}
    assert by_voice["default"].passed is False
    assert by_voice["default"].same_voice_sim < by_voice["default"].threshold
    assert by_voice["default"].anchor_self_sim == pytest.approx(1.0)
    assert by_voice["default"].threshold == pytest.approx(0.8)
    assert by_voice["default"].ratio < 0.8
    assert by_voice["owner"].passed is True
    assert by_voice["owner"].ratio == pytest.approx(1.0)
    assert result.min_ratio == pytest.approx(by_voice["default"].ratio)


def test_anchor_self_sim_compares_anchor_file_to_resynthesised_anchor(tmp_path: Path) -> None:
    turns: list[dict[str, object]] = [
        {"voice": "default", "language": "pa", "text": "ਅਅਅਅਅਅਅਅਅਅਅਅ"},
        {"voice": "default", "language": "pa", "text": "ਬਬਬਬਬਬਬਬਬਬਬਬ", "seed": 1338},
    ]
    manifest = render_stub_dialogue(tmp_path, turns)
    anchors = tmp_path / "anchors"
    anchor_path = anchors / "default" / "anchor.wav"
    anchor_path.parent.mkdir(parents=True)
    save_wav(sine(220.0, 1.0, sample_rate=24000), anchor_path)

    embeddings = DurationEmbeddings()
    result = run_dialogue_evaluation(
        manifest,
        similarity=embeddings.similarity,
        synthesizer_factory=StubDialogueSynth,
        anchors_dir=anchors,
    )
    assert len(result.voices) == 1
    voice = result.voices[0]
    anchor_audio = Audio(samples=np.zeros(16000, dtype=np.float32), sample_rate=16000)
    anchor_loaded = embeddings.embed(anchor_audio)  # duration 1.0 sanity
    assert anchor_loaded[0] == pytest.approx(1.0)
    resynth_chars = sum(1 for char in ANCHOR_TEXT if not char.isspace())
    expected_self_sim = float(
        cosine_similarity(np.array([1.0, 1.0]), np.array([resynth_chars * 0.02, 1.0]))
    )
    assert voice.anchor_self_sim == pytest.approx(expected_self_sim, abs=0.02)
    assert 0.0 < voice.anchor_self_sim < 1.0
    assert voice.threshold == pytest.approx(0.8 * voice.anchor_self_sim)
    assert voice.passed is True


def test_dialogue_cli_pass_fail_and_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(eval_cli, "build_dialogue_similarity", lambda config: DurationEmbeddings())
    monkeypatch.setattr(
        eval_cli,
        "build_synthesizer_factory",
        lambda engine, model_config_path=None: lambda: FakeSynthesizer(),
    )
    runner = CliRunner()
    anchors = tmp_path / "anchors"

    pass_turns: list[dict[str, object]] = [
        {"voice": "default", "language": "pa", "text": "ਅਅਅਅਅਅ"},
        {"voice": "default", "language": "pa", "text": "ਬਬਬਬਬਬ", "seed": 1338},
    ]
    pass_manifest = render_stub_dialogue(tmp_path, pass_turns)
    out = tmp_path / "results" / "dialogue.json"
    passed = runner.invoke(
        eval_app,
        [
            "dialogue",
            "--manifest",
            str(pass_manifest),
            "--out",
            str(out),
            "--engine",
            "fake",
            "--voices-dir",
            str(anchors),
        ],
    )
    assert passed.exit_code == 0, passed.output
    assert "DIALOGUE OK ratio=1.000" in passed.output
    payload = DialogueResult.model_validate_json(out.read_text(encoding="utf-8"))
    assert payload.passed is True

    fail_dir = tmp_path / "fail"
    fail_dir.mkdir()
    fail_turns: list[dict[str, object]] = [
        {"voice": "default", "language": "pa", "text": "ਅ"},
        {"voice": "default", "language": "pa", "text": "ਬ" * 80, "seed": 1338},
    ]
    # render_stub_dialogue writes under tmp_path; use a nested tmp directory.
    fail_registry = write_registry(fail_dir)
    fail_script = write_script(fail_dir, fail_turns)
    render_dialogue(
        fail_script,
        fail_dir / "dialogue",
        synthesizer=StubDialogueSynth(),
        voices_path=fail_registry,
    )
    fail_out = tmp_path / "results" / "dialogue-fail.json"
    failed = runner.invoke(
        eval_app,
        [
            "dialogue",
            "--manifest",
            str(fail_dir / "dialogue" / "manifest.json"),
            "--out",
            str(fail_out),
            "--engine",
            "fake",
            "--voices-dir",
            str(anchors),
        ],
    )
    assert failed.exit_code == 1, failed.output
    assert "DIALOGUE FAIL ratio=" in failed.output
    failed_payload = DialogueResult.model_validate_json(fail_out.read_text(encoding="utf-8"))
    assert failed_payload.passed is False

    missing = runner.invoke(
        eval_app,
        [
            "dialogue",
            "--manifest",
            str(tmp_path / "nope.json"),
            "--out",
            str(out),
            "--engine",
            "fake",
        ],
    )
    assert missing.exit_code == 1
    unknown_engine = runner.invoke(
        eval_app,
        [
            "dialogue",
            "--manifest",
            str(pass_manifest),
            "--out",
            str(out),
            "--engine",
            "banana",
        ],
    )
    assert unknown_engine.exit_code == 2

    single_turns: list[dict[str, object]] = [
        {"voice": "default", "language": "pa", "text": "ਅਅਅਅਅਅ"},
    ]
    single_dir = tmp_path / "single"
    single_dir.mkdir()
    single_registry = write_registry(single_dir)
    single_script = write_script(single_dir, single_turns)
    render_dialogue(
        single_script,
        single_dir / "dialogue",
        synthesizer=StubDialogueSynth(),
        voices_path=single_registry,
    )
    single = runner.invoke(
        eval_app,
        [
            "dialogue",
            "--manifest",
            str(single_dir / "dialogue" / "manifest.json"),
            "--out",
            str(out),
            "--engine",
            "fake",
        ],
    )
    assert single.exit_code == 1
    assert "two turns" in single.output


def test_build_dialogue_similarity_is_lazy() -> None:
    scorer = build_dialogue_similarity()
    assert scorer.model_id == "microsoft/wavlm-base-plus-sv"
    assert scorer.revision == "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e"


def test_report_renders_dialogue_table_and_check(tmp_path: Path) -> None:
    results = tmp_path / "results"
    shutil.copytree(FIXTURE_RESULTS, results)
    assert "## Dialogue" not in render_report(results)

    payload = {
        "schema_version": 1,
        "manifest": "artifacts/dialogue/manifest.json",
        "threshold_factor": 0.8,
        "voices": [
            {
                "voice": "default",
                "turns": 3,
                "anchor_self_sim": 0.95,
                "same_voice_sim": 0.90,
                "threshold": 0.76,
                "ratio": 0.947368,
                "passed": True,
            },
            {
                "voice": "owner",
                "turns": 2,
                "anchor_self_sim": 1.0,
                "same_voice_sim": 0.70,
                "threshold": 0.8,
                "ratio": 0.7,
                "passed": False,
            },
        ],
        "passed": False,
        "min_ratio": 0.7,
        "git_sha": "fixture",
        "created_at": "2026-01-01T00:00:00Z",
    }
    (results / "dialogue.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    report = render_report(results)
    assert "## Dialogue" in report
    assert "| Voice | Turns | Same-voice SIM | Anchor self-SIM | Ratio | Check |" in report
    assert "| default | 3 | 0.900 | 0.950 | 0.947 | pass |" in report
    assert "| owner | 2 | 0.700 | 1.000 | 0.700 | fail |" in report

    write_report(results)
    assert check_report(results) is True
    data = json.loads((results / "dialogue.json").read_text(encoding="utf-8"))
    data["voices"][0]["same_voice_sim"] = 0.11
    (results / "dialogue.json").write_text(json.dumps(data) + "\n", encoding="utf-8")
    assert check_report(results) is False
