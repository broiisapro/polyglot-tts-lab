"""An adapter that is trained to the end isn't trained again."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from tests.scale.scoring_fakes import fake_evaluation, write_adapter

from polyglot_tts.config import load_train_config
from polyglot_tts.data import build as data_build
from polyglot_tts.eval import cli as eval_cli
from polyglot_tts.model import loader as model_loader
from polyglot_tts.scale import runner
from polyglot_tts.scale.finished import finished_steps
from polyglot_tts.train import dataset as train_dataset

CONFIG = load_train_config("configs/train/ur.yaml").model_copy(
    update={"early_stop_patience": 4, "early_stop_min_steps": 0}
)


def write_run(tmp_path: Path, losses: list[float], *, best: int, **meta: Any) -> Path:
    """A run that validated every 250 steps, and the adapter it saved at `best`."""
    adapter = write_adapter(tmp_path / "adapters/scale/ur-1h")
    notes = {"steps": best, "manifest_sha256": "data", "run_dir": "artifacts/runs/ur/r1", **meta}
    (adapter / "meta.json").write_text(json.dumps(notes), encoding="utf-8")
    run = tmp_path / "runs/ur/r1"
    run.mkdir(parents=True)
    rows: list[dict[str, float]] = []
    for number, loss in enumerate(losses, start=1):
        rows += [{"step": number * 250, "loss": 1.0}, {"step": number * 250, "val_loss": loss}]
    (run / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return adapter


def steps(
    tmp_path: Path, adapter: Path, *, max_steps: int = 3000, data: str = "data"
) -> int | None:
    return finished_steps(
        adapter,
        tmp_path / "runs/ur",
        manifest_sha256=data,
        config=CONFIG,
        max_steps=max_steps,
    )


def test_a_run_that_stopped_early_or_reached_its_last_step_is_finished(tmp_path: Path) -> None:
    early = write_run(tmp_path / "a", [5, 4, 4.1, 4.2, 4.0, 4.3], best=500)
    assert steps(tmp_path / "a", early) == 1500
    full = write_run(tmp_path / "b", [5, 4, 3], best=750)
    assert steps(tmp_path / "b", full, max_steps=750) == 750


def test_a_run_that_was_cut_off_is_not_finished(tmp_path: Path) -> None:
    adapter = write_run(tmp_path, [5, 4, 4.1, 4.2, 4.3], best=500)
    assert steps(tmp_path, adapter) is None


@pytest.mark.parametrize(
    "problem", ["other data", "other checkpoint", "weights", "metrics", "meta"]
)
def test_anything_unclear_means_training(tmp_path: Path, problem: str) -> None:
    best = 250 if problem == "other checkpoint" else 750
    adapter = write_run(tmp_path, [5, 4, 3], best=best)
    if problem == "weights":
        (adapter / "lora/adapter_model.safetensors").unlink()
    if problem == "metrics":
        (tmp_path / "runs/ur/r1/metrics.jsonl").unlink()
    if problem == "meta":
        (adapter / "meta.json").write_text('{"steps":', encoding="utf-8")
    data = "new" if problem == "other data" else "data"
    assert steps(tmp_path, adapter, max_steps=750, data=data) is None


def test_scale_run_goes_straight_to_scoring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifacts = tmp_path / "artifacts"
    adapter = write_run(artifacts, [5, 4, 4.1, 4.2, 4.3, 4.4], best=500)
    manifests = tmp_path / "data/processed/ur/h1"

    def build(*_args: Any, **_kwargs: Any) -> object:
        manifests.mkdir(parents=True)
        for name in ("train.jsonl", "val.jsonl"):
            (manifests / name).write_text("{}\n", encoding="utf-8")
        return object()

    def no_training(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("the model was loaded to train again")

    items = tmp_path / "data/eval/fleurs100/ur.jsonl"
    items.parent.mkdir(parents=True)
    items.write_text("{}\n", encoding="utf-8")
    shutil.copytree("configs", tmp_path / "configs")
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(data_build, "build_fleurs_manifests", build)
    monkeypatch.setattr(train_dataset, "manifest_sha256", lambda _paths: "data")
    monkeypatch.setattr(model_loader, "load_chatterbox", no_training)
    monkeypatch.setattr(model_loader, "available_devices", lambda: ["cpu"])
    monkeypatch.setattr(eval_cli, "evaluate_language", fake_evaluation(calls))
    result = runner.run_local_scale(
        "ur",
        1.0,
        data_root=tmp_path / "data",
        artifacts_root=artifacts,
        results_root=tmp_path / "results",
        configs_root=tmp_path / "configs",
    )
    assert result.steps == 1500
    assert [call["adapter"] for call in calls] == [str(adapter)]
