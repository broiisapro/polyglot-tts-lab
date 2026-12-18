"""`ptl train` CLI exit codes without loading real weights."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from polyglot_tts.train import cli
from polyglot_tts.train.trainer import TrainSummary
from tests.train.helpers import LANGUAGE, make_config


def test_train_cli_exits_non_zero_when_checkpoint_already_reached_the_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = make_config(lang=LANGUAGE, max_steps=4)
    cfg_path = tmp_path / "train.yaml"
    cfg_path.write_text("lang: pa\n", encoding="utf-8")
    run_dir = tmp_path / "runs" / LANGUAGE / "20261218-000000"

    class FakeTrainer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs
            self.distinct_shapes = 0

        def train(self, *args: object, **kwargs: object) -> TrainSummary:
            del args, kwargs
            return TrainSummary(
                lang=LANGUAGE,
                run_dir=run_dir,
                adapter_dir=None,
                steps=4,
                losses=[],
                best_val_loss=None,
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
        lambda *args, **kwargs: SimpleNamespace(rebuilt=False, n_utts=0, elapsed_s=0.0),
    )
    monkeypatch.setattr(
        cli, "build_trainable_model", lambda *args, **kwargs: SimpleNamespace(warnings=[])
    )
    monkeypatch.setattr(cli, "latest_run_dir", lambda runs_dir, lang: run_dir)
    monkeypatch.setattr(cli, "Trainer", FakeTrainer)

    result = CliRunner().invoke(
        cli.app, ["--config", str(cfg_path), "--resume", "--max-steps", "4"]
    )

    assert result.exit_code != 0
    assert "nothing to train" in result.output.lower()
