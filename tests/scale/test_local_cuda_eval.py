"""Local scaling runner on a CUDA device uses the CUDA model and ASR backend."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

from polyglot_tts.cli import app as root_app

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_eval_summary(path: Path, lang: str, backend: str) -> None:
    payload = json.loads(
        (REPO_ROOT / "tests" / "fixtures" / "results" / "eval" / "pa.json").read_text(
            encoding="utf-8"
        )
    )
    payload["lang"] = lang
    payload["asr"].update({"backend": backend, "model": "large-v3", "revision": "n/a"})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")


def test_local_scale_runner_uses_cuda_model_config_and_cuda_asr_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    (tmp_path / "assets" / "tokenizer").mkdir(parents=True)
    eval_dir = tmp_path / "data" / "eval" / "fleurs100"
    eval_dir.mkdir(parents=True)
    (eval_dir / "pa.jsonl").write_text("{}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    from polyglot_tts.data import build as build_mod
    from polyglot_tts.eval import cli as eval_cli
    from polyglot_tts.model import loader as model_loader
    from polyglot_tts.train import dataset, precompute, trainer

    seen: dict[str, Any] = {}

    def fake_build(config: Any, **kwargs: Any) -> SimpleNamespace:
        budget = Path(kwargs["out_dir"]) / config.code / f"h{float(kwargs['train_hours']):g}"
        budget.mkdir(parents=True, exist_ok=True)
        for split in ("train", "val"):
            (budget / f"{split}.jsonl").write_text("{}\n", encoding="utf-8")
        return SimpleNamespace(available_hours=10.0, train_hours=float(kwargs["train_hours"]))

    class FakeTrainer:
        def __init__(self, model: Any, config: Any, run_dir: Path, **kwargs: Any) -> None:
            seen["config"] = config
            self.config = config
            self.distinct_shapes = 1

        def train(self, train_samples: Any, val_samples: Any) -> Any:
            return SimpleNamespace(
                steps=self.config.max_steps,
                losses=[0.5],
                best_val_loss=0.5,
                adapter_dir=Path(seen.get("adapter_dir", "artifacts/adapters/scale/pa-1h")),
                elapsed_s=0.0,
            )

    def fake_evaluate(**kwargs: Any) -> int:
        seen["eval"] = kwargs
        _write_eval_summary(Path(kwargs["out"]), kwargs["lang"], str(kwargs.get("asr") or "mlx"))
        return 0

    monkeypatch.setattr(build_mod, "build_fleurs_manifests", fake_build)
    monkeypatch.setattr(model_loader, "available_devices", lambda: ["cuda", "cpu"])
    monkeypatch.setattr(
        model_loader, "load_chatterbox", lambda config, device=None: SimpleNamespace()
    )
    monkeypatch.setattr(
        precompute,
        "precompute_language",
        lambda *a, **k: SimpleNamespace(rebuilt=True, n_utts=1, elapsed_s=0.0),
    )
    monkeypatch.setattr(dataset, "load_manifests", lambda paths: [SimpleNamespace(split="train")])
    monkeypatch.setattr(dataset, "load_samples", lambda cache, rows: [])
    monkeypatch.setattr(dataset, "manifest_sha256", lambda paths: "sha")
    monkeypatch.setattr(
        trainer, "build_trainable_model", lambda *a, **k: SimpleNamespace(warnings=[])
    )
    monkeypatch.setattr(
        trainer, "new_run_dir", lambda runs_dir, lang: Path(runs_dir) / lang / "run1"
    )
    monkeypatch.setattr(trainer, "Trainer", FakeTrainer)
    monkeypatch.setattr(eval_cli, "evaluate_language", fake_evaluate)

    command = ["scale", "run", "--lang", "pa", "--hours", "1", "--local", "--device", "cuda"]
    refused = CliRunner().invoke(root_app, [*command, "--repetition-stop", "1"])
    assert refused.exit_code == 1 and "repetition_stop" in refused.output
    assert seen == {}, "a wrong rule must be refused before training"

    result = CliRunner().invoke(root_app, [*command, "--repetition-stop", "3"])
    assert result.exit_code == 0, result.output
    assert seen["eval"]["repetition_stop"] == 3
    assert seen["eval"]["spell_out_numbers"] is False
    assert seen["eval"]["asr"] == "faster-whisper-cuda"
    assert (
        Path(seen["eval"]["model_config"]).resolve()
        == (tmp_path / "configs" / "scale" / "model_cuda.json").resolve()
    )
    assert seen["config"].device == "cuda"
    point = json.loads(
        (tmp_path / "results" / "scaling" / "pa-1h.json").read_text(encoding="utf-8")
    )
    assert point["eval_summary"]["asr"]["backend"] == "faster-whisper-cuda"
    assert point["gpu"] == "cuda"
