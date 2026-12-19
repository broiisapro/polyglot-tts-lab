"""Cloud job commands use the CUDA-permitting model config for every step."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

from polyglot_tts.cloud.pipeline import build_job_payload
from polyglot_tts.cloud.scale import write_cloud_model_config
from polyglot_tts.config import load_model_config
from polyglot_tts.model import loader
from polyglot_tts.train import cli
from polyglot_tts.train.trainer import TrainSummary
from tests.train.helpers import make_config

REPO_ROOT = Path(__file__).resolve().parents[2]


def _cloud_config(tmp_path: Path) -> Path:
    return write_cloud_model_config(
        tmp_path / "configs" / "scale" / "model_cuda.json",
        base_model_config=REPO_ROOT / "configs" / "model.yaml",
    )


def _cuda_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(loader, "available_devices", lambda: ["cuda", "cpu"])


def test_every_cloud_job_command_passes_the_cloud_model_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cloud_config = _cloud_config(tmp_path)
    job = build_job_payload(
        "uk",
        10.0,
        steps=10000,
        provider="modal",
        gpu="A100 40GB",
        cost_usd=11.11,
        scale_config=tmp_path / "configs" / "scale" / "uk-10h.yaml",
        cloud_model_config=cloud_config,
    )
    precompute, train, evaluate = job["commands"]
    for command in (precompute, train, evaluate):
        assert "--model-config" in command
        assert command[command.index("--model-config") + 1] == str(cloud_config)
    config = load_model_config(cloud_config)
    _cuda_available(monkeypatch)
    assert loader.select_device(config, "cuda") == "cuda"


def test_precompute_accepts_model_config_and_selects_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cloud_config = _cloud_config(tmp_path)
    _cuda_available(monkeypatch)
    manifest = tmp_path / "train.jsonl"
    manifest.write_text("{}\n", encoding="utf-8")
    seen: dict[str, Any] = {}

    def fake_load_chatterbox(config: Any, device: str | None = None) -> Any:
        seen["device"] = loader.select_device(config, device)
        seen["config"] = config
        return SimpleNamespace()

    monkeypatch.setattr(cli, "load_chatterbox", fake_load_chatterbox)
    monkeypatch.setattr(
        cli,
        "precompute_language",
        lambda *args, **kwargs: SimpleNamespace(
            rebuilt=True, n_utts=1, elapsed_s=0.0, lang="uk", cache_dir=tmp_path / "cache"
        ),
    )
    result = CliRunner().invoke(
        cli.app,
        [
            "precompute",
            "--lang",
            "uk",
            "--manifests",
            str(manifest),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--device",
            "cuda",
            "--model-config",
            str(cloud_config),
        ],
    )
    assert result.exit_code == 0, result.output
    assert seen["device"] == "cuda"
    assert seen["config"].devices == ["cuda", "cpu"]


def test_train_accepts_model_config_and_selects_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cloud_config = _cloud_config(tmp_path)
    _cuda_available(monkeypatch)
    train_config = make_config(lang="uk", max_steps=1)
    cfg_path = tmp_path / "uk.yaml"
    cfg_path.write_text("lang: uk\n", encoding="utf-8")
    run_dir = tmp_path / "runs" / "uk" / "20261219-000000"
    seen: dict[str, Any] = {}

    class FakeTrainer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.distinct_shapes = 1

        def train(self, *args: object, **kwargs: object) -> TrainSummary:
            return TrainSummary(
                lang="uk",
                run_dir=run_dir,
                adapter_dir=None,
                steps=1,
                losses=[0.5],
                best_val_loss=0.5,
                elapsed_s=0.1,
            )

    def fake_load_chatterbox(config: Any, device: str | None = None) -> Any:
        seen["device"] = loader.select_device(config, device)
        seen["config"] = config
        return SimpleNamespace()

    monkeypatch.setattr(cli, "load_train_config", lambda path: train_config)
    monkeypatch.setattr(cli, "_manifest_paths", lambda manifests, lang: [tmp_path / "train.jsonl"])
    monkeypatch.setattr(cli, "manifest_sha256", lambda paths: "sha")
    monkeypatch.setattr(cli, "load_manifests", lambda paths: [SimpleNamespace(split="train")])
    monkeypatch.setattr(cli, "load_samples", lambda cache, rows: [])
    monkeypatch.setattr(cli, "load_chatterbox", fake_load_chatterbox)
    monkeypatch.setattr(
        cli,
        "precompute_language",
        lambda *args, **kwargs: SimpleNamespace(rebuilt=False, n_utts=1, elapsed_s=0.0),
    )
    monkeypatch.setattr(
        cli, "build_trainable_model", lambda *args, **kwargs: SimpleNamespace(warnings=[])
    )
    monkeypatch.setattr(cli, "Trainer", FakeTrainer)
    result = CliRunner().invoke(
        cli.app,
        [
            "--config",
            str(cfg_path),
            "--device",
            "cuda",
            "--model-config",
            str(cloud_config),
            "--runs-dir",
            str(tmp_path / "runs"),
            "--adapters-dir",
            str(tmp_path / "adapters"),
            "--tokenizer-dir",
            str(tmp_path / "tokenizer"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert seen["device"] == "cuda"
    assert seen["config"].devices == ["cuda", "cpu"]
