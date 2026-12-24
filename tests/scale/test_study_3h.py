"""The scaling study's own 3 h models, kept apart from the published ones."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests.scale.scoring_fakes import fake_evaluation, write_adapter, write_old_point
from typer.testing import CliRunner

from polyglot_tts.cli import app as root_app
from polyglot_tts.cloud.pipeline import build_job_payload
from polyglot_tts.data import build as data_build
from polyglot_tts.data import cv as data_cv
from polyglot_tts.data import prepared
from polyglot_tts.eval import cli as eval_cli
from polyglot_tts.eval.scaling import ScalingPoint
from polyglot_tts.model import loader as model_loader
from polyglot_tts.scale import runner
from polyglot_tts.train import dataset, precompute, trainer

REPO_ROOT = Path(__file__).resolve().parents[2]


class FakeTraining:
    """Stands in for the trainer: validates and saves every 250 steps."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.cut_after: int | None = None
        self.starts: list[int] = []
        self.manifests: list[Path] = []
        self.configs: list[Any] = []
        outer = self

        class Trainer:
            def __init__(self, _model: Any, config: Any, run_dir: Path, **kwargs: Any) -> None:
                self.config, self.run_dir, self.kwargs = config, run_dir, kwargs

            def train(self, *_samples: Any, resume: bool = False) -> Any:
                return outer._train(self, resume)

        monkeypatch.setattr(trainer, "Trainer", Trainer)
        monkeypatch.setattr(trainer, "build_trainable_model", lambda *_a, **_k: SimpleNamespace())
        monkeypatch.setattr(model_loader, "load_chatterbox", lambda *_a, **_k: SimpleNamespace())
        monkeypatch.setattr(model_loader, "available_devices", lambda: ["cuda", "cpu"])
        monkeypatch.setattr(precompute, "precompute_language", lambda *_a, **_k: None)
        monkeypatch.setattr(dataset, "load_manifests", self._load)
        monkeypatch.setattr(dataset, "load_samples", lambda *_a: [])
        monkeypatch.setattr(dataset, "manifest_sha256", lambda paths: str(sorted(map(str, paths))))

    def _load(self, paths: list[Path]) -> list[Any]:
        self.manifests = list(paths)
        return [SimpleNamespace(split="train")]

    def _train(self, run: Any, resume: bool) -> Any:
        checkpoints = run.run_dir / "checkpoints"
        done = sorted(int(path.name[5:]) for path in checkpoints.glob("step_*")) if resume else []
        start = done[-1] if done else 0
        self.starts.append(start)
        self.configs.append(run.config)
        run.run_dir.mkdir(parents=True, exist_ok=True)
        for step in range(start + 250, run.kwargs["max_steps"] + 1, 250):
            if self.cut_after is not None and step > self.cut_after:
                raise KeyboardInterrupt
            with (run.run_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"step": step, "val_loss": 10.0 - step / 1000}) + "\n")
            adapter = write_adapter(run.kwargs["adapter_dir"], content=str(step))
            meta = {
                "steps": step,
                "run_dir": str(run.run_dir),
                "manifest_sha256": run.kwargs["manifest_sha256"],
            }
            (adapter / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
            (checkpoints / f"step_{step:08d}").mkdir(parents=True)
            (checkpoints / f"step_{step:08d}" / "state.pt").write_bytes(b"state")
        return SimpleNamespace(steps=run.kwargs["max_steps"])


@pytest.fixture
def calls() -> list[dict[str, Any]]:
    return []


@pytest.fixture
def training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]]
) -> FakeTraining:
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    for lang in ("pa", "uk"):
        for folder in ("data/eval/fleurs100", f"data/processed/{lang}"):
            (tmp_path / folder).mkdir(parents=True, exist_ok=True)
        (tmp_path / f"data/eval/fleurs100/{lang}.jsonl").write_text("{}\n", encoding="utf-8")
        for name in ("train.jsonl", "val.jsonl"):
            (tmp_path / "data/processed" / lang / name).write_text("{}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(eval_cli, "evaluate_language", fake_evaluation(calls))
    monkeypatch.setattr(prepared, "why_incomplete", lambda *_a, **_k: None)

    def no_build(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("the 3 h set is already there")

    monkeypatch.setattr(data_build, "build_fleurs_manifests", no_build)
    monkeypatch.setattr(data_cv, "prepare_cv", no_build)
    return FakeTraining(monkeypatch)


def _run(lang: str = "pa", hours: float = 3.0) -> runner.LocalScaleResult:
    return runner.run_local_scale(lang, hours, device="cuda", repetition_stop=3)


@pytest.mark.parametrize("lang", ["pa", "uk"])
def test_a_3h_run_never_touches_the_published_point(training: FakeTraining, lang: str) -> None:
    published = write_adapter(Path("main") / lang, content="published")
    old = write_old_point(Path("results"), lang, 3.0, published, steps=750)
    before = old.read_bytes()
    result = _run(lang)
    assert result.result_path == Path(f"results/scaling/{lang}-3h-study.json")
    assert result.adapter_dir == Path(f"artifacts/adapters/scale/{lang}-3h-study")
    assert old.read_bytes() == before
    point = ScalingPoint.model_validate_json(result.result_path.read_text(encoding="utf-8"))
    assert point.variant == "study" and point.train_hours == 3.0
    # Trained like the other points: 16 bits, the study's step limit, the same 3 h set.
    assert [(c.dtype, c.device, c.max_steps) for c in training.configs] == [("bf16", "cuda", 3000)]
    folder = Path("data/processed") / lang
    assert training.manifests == [folder / "train.jsonl", folder / "val.jsonl"]


def test_an_incomplete_3h_set_is_built_again(
    training: FakeTraining, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[float] = []

    def build(*_args: Any, train_hours: float, **_kwargs: Any) -> object:
        built.append(train_hours)
        return SimpleNamespace(available_hours=4.3)

    monkeypatch.setattr(prepared, "why_incomplete", lambda *_a, **_k: "a clip is missing")
    monkeypatch.setattr(data_build, "build_fleurs_manifests", build)
    _run()
    assert built == [3.0]
    assert training.manifests[0] == Path("data/processed/pa/h3/train.jsonl")


def test_a_run_that_was_cut_off_goes_on_from_its_checkpoint(training: FakeTraining) -> None:
    training.cut_after = 1000
    with pytest.raises(KeyboardInterrupt):
        _run()
    training.cut_after = None
    assert _run().steps == 3000
    assert training.starts == [0, 1000]
    assert len(list(Path("artifacts/runs/pa").iterdir())) == 1
    _run()
    assert training.starts == [0, 1000]  # complete: only scored


@pytest.mark.parametrize("change", ["settings", "data", "checkpoint", "note"])
def test_a_cut_off_run_made_differently_is_not_continued(
    training: FakeTraining, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    training.cut_after = 500
    with pytest.raises(KeyboardInterrupt):
        _run()
    training.cut_after = None
    run = next(Path("artifacts/runs/pa").iterdir())
    if change == "settings":
        base = Path("configs/train/_base.yaml")
        base.write_text(base.read_text().replace("lr: 0.0001", "lr: 0.0002"), encoding="utf-8")
    if change == "data":
        monkeypatch.setattr(dataset, "manifest_sha256", lambda _paths: "other")
    if change == "checkpoint":
        shutil.rmtree(run / "checkpoints")
    if change == "note":
        (run / "scale-run.json").unlink()
    new_run = Path("artifacts/runs/pa/second")
    monkeypatch.setattr(trainer, "new_run_dir", lambda *_a: new_run)
    _run()
    assert training.starts == [0, 0] and new_run.is_dir()


def test_rescoring_covers_the_study_model_and_the_published_one(
    training: FakeTraining, calls: list[dict[str, Any]]
) -> None:
    _run()
    write_adapter(Path("main/artifacts/adapters/pa"), steps=750, content="published")
    calls.clear()
    args = ["scale", "rescore", "--lang", "pa", "--main-adapters", "main", "--device", "cuda"]
    result = CliRunner().invoke(root_app, [*args, "--repetition-stop", "2"])
    assert result.exit_code == 0, result.output
    assert "RESCORED pa 3h-study rule=2" in result.output
    assert {Path(call["adapter"]).name for call in calls} == {"pa", "pa-3h-study"}
    assert len({str(call["out"]) for call in calls}) == 2
    points = {
        path.name: ScalingPoint.model_validate_json(path.read_text(encoding="utf-8"))
        for path in Path("results/scaling").iterdir()
    }
    assert {name: point.variant for name, point in points.items()} == {
        "pa-3h.json": None,
        "pa-3h-study.json": "study",
    }
    assert points["pa-3h-study.json"].steps == 3000
    assert Path("results/scaling-rule-3/pa-3h-study.json").is_file()
    again = CliRunner().invoke(root_app, [*args, "--repetition-stop", "2"])
    assert "scored=0 skipped=2" in again.output


def test_a_rented_gpu_uses_the_same_names() -> None:
    job = build_job_payload("pa", 3.0, steps=3000, provider="modal", gpu="A100", cost_usd=1.0)
    assert job["adapter_dir"] == "artifacts/adapters/scale/pa-3h-study"
    assert job["result_path"] == "results/scaling/pa-3h-study.json"
