"""Finished scaling adapters can be scored again under one stop rule."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from tests.scale.scoring_fakes import (
    fake_evaluation,
    summary_for,
    write_adapter,
    write_old_point,
)
from typer.testing import CliRunner

from polyglot_tts.cli import app as root_app
from polyglot_tts.eval import cli as eval_cli
from polyglot_tts.eval.scaling import ScalingPoint, load_scaling_points
from polyglot_tts.model import loader as model_loader
from polyglot_tts.scale.session import language_lock

REPO_ROOT = Path(__file__).resolve().parents[2]
MAX_HOURS = 6.121715  # the file name says 6.12171 or 6.12172, the point the full number


@pytest.fixture
def calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """A working folder with two finished points, one in training and a main adapter."""
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    items = tmp_path / "data" / "eval" / "fleurs100" / "pa.jsonl"
    items.parent.mkdir(parents=True)
    items.write_text("{}\n", encoding="utf-8")
    scale = tmp_path / "artifacts" / "adapters" / "scale"
    for hours, steps in ((1.0, 1000), (MAX_HOURS, 6000)):
        adapter = write_adapter(scale / f"pa-{hours:g}h", content=f"{hours}")
        write_old_point(tmp_path / "results", "pa", hours, adapter, steps=steps)
    write_adapter(scale / "pa-9h")
    write_adapter(scale / "ta-1h")
    write_adapter(tmp_path / "main" / "artifacts" / "adapters" / "pa", steps=750)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(model_loader, "available_devices", lambda: ["cuda", "cpu"])
    recorded: list[dict[str, Any]] = []
    monkeypatch.setattr(eval_cli, "evaluate_language", fake_evaluation(recorded))
    return recorded


def _rescore(*extra: str, rule: str = "3", code: int = 0) -> str:
    args = ["scale", "rescore", "--lang", "pa", "--repetition-stop", rule, "--device", "cuda"]
    result = CliRunner().invoke(root_app, [*args, "--main-adapters", "main", *extra])
    assert result.exit_code == code, result.output
    return result.output


def _point(name: str) -> ScalingPoint:
    path = Path("results") / name
    return ScalingPoint.model_validate_json(path.read_text(encoding="utf-8"))


def test_every_finished_adapter_gets_a_point_with_the_rule(calls: list[dict[str, Any]]) -> None:
    label = f"pa-{MAX_HOURS:g}h.json"
    old = {name: (Path("results/scaling") / name).read_bytes() for name in ("pa-1h.json", label)}
    output = _rescore()
    assert "scored=3 skipped=0 unfinished=1" in output
    assert [call["spell_out_numbers"] for call in calls] == [False] * 3
    assert "UNFINISHED pa 9h" in output
    points = {point.train_hours: point for _, point in load_scaling_points("results")["pa"]}
    assert set(points) == {1.0, 3.0, MAX_HOURS}
    for point in points.values():
        assert point.eval_summary.repetition_stop == 3
        assert point.eval_summary.asr.backend == "faster-whisper-cuda"
        assert point.eval_summary.adapter.train_hours == point.train_hours
    assert {hours: point.steps for hours, point in points.items()} == {
        1.0: 1000,
        3.0: 750,
        MAX_HOURS: 6000,
    }
    for name, content in old.items():
        assert (Path("results/scaling-rule-2") / name).read_bytes() == content
    assert {call["repetition_stop"] for call in calls} == {3}
    assert all(Path(call["audio_root"]) == Path("artifacts/eval_audio") for call in calls)
    assert all("scaling-rule-3" in str(call["out"]) for call in calls)


def test_finished_points_are_skipped_and_an_interruption_carries_on(
    calls: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = fake_evaluation(calls, fail=lambda call: "main" in str(call["adapter"]))
    monkeypatch.setattr(eval_cli, "evaluate_language", broken)
    assert "evaluation failed" in _rescore(code=1)
    assert _point("scaling/pa-1h.json").eval_summary.repetition_stop == 3
    assert not Path("results/scaling/pa-3h.json").exists()

    calls.clear()
    monkeypatch.setattr(eval_cli, "evaluate_language", fake_evaluation(calls))
    assert "scored=2 skipped=1" in _rescore()
    assert [Path(call["adapter"]).name for call in calls] == ["pa", f"pa-{MAX_HOURS:g}h"]

    calls.clear()
    assert "scored=0 skipped=3" in _rescore()
    assert calls == []


def test_a_changed_adapter_or_rule_is_scored_again(calls: list[dict[str, Any]]) -> None:
    _rescore()
    calls.clear()
    write_adapter(Path("main/artifacts/adapters/pa"), steps=900, content="new")
    _rescore()
    assert [Path(call["adapter"]).name for call in calls] == ["pa"]
    assert _point("scaling-rule-3/pa-3h.json").steps == 750
    assert _point("scaling/pa-3h.json").steps == 900
    _rescore(rule="3@aligned80")
    assert _point("scaling/pa-1h.json").eval_summary.repetition_stop == "3@aligned80"
    assert Path("results/scaling-rule-3/pa-3h.2.json").is_file()


def test_a_point_from_before_the_retry_settings_is_scored_again(
    calls: list[dict[str, Any]],
) -> None:
    _rescore()
    path = Path("results/scaling/pa-1h.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["eval_summary"]["asr"]["retry"] = None
    path.write_text(json.dumps(payload), encoding="utf-8")
    calls.clear()
    assert "scored=1 skipped=2" in _rescore()


def test_a_training_session_keeps_its_lock_and_two_rescores_do_not_collide(
    calls: list[dict[str, Any]],
) -> None:
    locks = Path("locks")
    with language_lock(locks, "pa", "training"):
        _rescore("--lock-dir", "locks", "--session-id", "s1")
        assert json.loads((locks / "pa.lock").read_text())["session_id"] == "training"
    with language_lock(locks / "rescore", "pa", "s2"):
        output = _rescore("--lock-dir", "locks", "--session-id", "s1", code=1)
    assert "already locked by session 's2'" in output


def test_bad_rule_and_missing_main_adapter_are_refused(calls: list[dict[str, Any]]) -> None:
    assert "repetition_stop" in _rescore(rule="1", code=1)
    shutil.rmtree("main/artifacts")
    assert "main adapter for pa not found" in _rescore(code=1)
    assert calls == []


def test_recording_a_point_keeps_the_one_with_the_old_rule(calls: list[dict[str, Any]]) -> None:
    adapter = Path("main/artifacts/adapters/pa")
    old = write_old_point(Path("results"), "pa", 3.0, adapter, steps=750).read_bytes()
    summary = Path("summary.json")
    summary.write_text(summary_for("pa", adapter, rule=3, ft_cer=0.1).model_dump_json())
    args = ["scale", "record-point", "--lang", "pa", "--hours", "3"]
    result = CliRunner().invoke(root_app, [*args, "--eval-summary", str(summary)])
    assert result.exit_code == 0, result.output
    assert Path("results/scaling-rule-2/pa-3h.json").read_bytes() == old
    assert _point("scaling/pa-3h.json").eval_summary.repetition_stop == 3
