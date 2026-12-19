"""Explicit adapter output directory option on the train command."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from polyglot_tts.train import cli
from polyglot_tts.train.trainer import TrainSummary
from tests.train.helpers import make_config


def test_train_cli_accepts_explicit_adapter_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = make_config(lang="uk", max_steps=1)
    cfg_path = tmp_path / "uk.yaml"
    cfg_path.write_text("lang: uk\n", encoding="utf-8")
    run_dir = tmp_path / "runs" / "uk" / "20261219-000000"
    adapter_dir = tmp_path / "artifacts" / "adapters" / "scale" / "uk-10h"
    captured: dict[str, object] = {}

    class FakeTrainer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            captured.update(kwargs)
            self.distinct_shapes = 1

        def train(self, *args: object, **kwargs: object) -> TrainSummary:
            return TrainSummary(
                lang="uk",
                run_dir=run_dir,
                adapter_dir=adapter_dir,
                steps=1,
                losses=[0.5],
                best_val_loss=0.5,
                elapsed_s=0.1,
            )

    monkeypatch.setattr(cli, "load_train_config", lambda path: config)
    monkeypatch.setattr(cli, "load_model_config", lambda path: SimpleNamespace(revision="rev"))
    monkeypatch.setattr(cli, "_find_repo_file", lambda relative: Path("configs/model.yaml"))
    monkeypatch.setattr(cli, "_manifest_paths", lambda manifests, lang: [tmp_path / "train.jsonl"])
    monkeypatch.setattr(cli, "manifest_sha256", lambda paths: "sha")
    monkeypatch.setattr(cli, "load_manifests", lambda paths: [SimpleNamespace(split="train")])
    monkeypatch.setattr(cli, "load_samples", lambda cache, rows: [])
    monkeypatch.setattr(cli, "load_chatterbox", lambda model_config, device=None: SimpleNamespace())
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
            "--max-steps",
            "1",
            "--adapter-dir",
            str(adapter_dir),
            "--runs-dir",
            str(tmp_path / "runs"),
            "--tokenizer-dir",
            str(tmp_path / "tokenizer"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["adapter_dir"] == adapter_dir
