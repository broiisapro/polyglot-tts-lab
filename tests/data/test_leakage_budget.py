"""Leakage check covers budget manifests and recomputes text_norm."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from polyglot_tts.data import cli as data_cli
from tests.data.test_leakage import _eval_item, _manifest_row


def test_eval_sentence_in_budget_train_dir_is_detected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    processed = tmp_path / "data" / "processed" / "pa"
    eval_dir = tmp_path / "data" / "eval" / "fleurs100"
    budget = processed / "h10"
    budget.mkdir(parents=True)
    eval_dir.mkdir(parents=True)
    train_row = _manifest_row("fleurs_pa_in_train_root", split="train", text="ਪਹਿਲਾ ਵਾਕ")
    val_row = _manifest_row("fleurs_pa_in_val_root", split="val", text="ਦੂਜਾ ਵਾਕ")
    (processed / "train.jsonl").write_text(json.dumps(train_row) + "\n", encoding="utf-8")
    (processed / "val.jsonl").write_text(json.dumps(val_row) + "\n", encoding="utf-8")
    budget_row = _manifest_row("fleurs_pa_in_budget_1", split="train", text="ਤੀਜਾ ਵਾਕ")
    (budget / "train.jsonl").write_text(json.dumps(budget_row) + "\n", encoding="utf-8")
    (budget / "val.jsonl").write_text(json.dumps(val_row) + "\n", encoding="utf-8")
    (eval_dir / "pa.jsonl").write_text(
        json.dumps(_eval_item("fleurs_pa_in_eval_1", text="ਤੀਜਾ ਵਾਕ")) + "\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(data_cli.app, ["leakage-check"])
    assert result.exit_code == 1, result.output
    assert "LEAKAGE 1" in result.output
    assert "h10/train.jsonl" in result.output
    assert "fleurs_pa_in_budget_1" in result.output


def test_stale_cedilla_text_norm_is_recomputed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    processed = tmp_path / "data" / "processed" / "ro"
    eval_dir = tmp_path / "data" / "eval" / "fleurs100"
    processed.mkdir(parents=True)
    eval_dir.mkdir(parents=True)
    train = _manifest_row("fleurs_ro_in_train_1", split="train", text="ţară", lang="ro")
    train["text_norm"] = "ţară"  # stale cedilla normalisation
    val = _manifest_row("fleurs_ro_in_val_1", split="val", text="altă", lang="ro")
    val["text_norm"] = "altă"
    ev = _eval_item("fleurs_ro_in_eval_1", text="țară", lang="ro")
    ev["text_norm"] = "țară"
    (processed / "train.jsonl").write_text(json.dumps(train) + "\n", encoding="utf-8")
    (processed / "val.jsonl").write_text(json.dumps(val) + "\n", encoding="utf-8")
    (eval_dir / "ro.jsonl").write_text(json.dumps(ev) + "\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(data_cli.app, ["leakage-check"])
    assert result.exit_code == 1, result.output
    assert "LEAKAGE 1" in result.output
