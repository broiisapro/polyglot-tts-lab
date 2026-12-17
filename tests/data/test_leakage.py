"""Leakage check (FR-1.5), including the named classic-bug test.

The default mode reads `data/processed/<code>/{train,val}.jsonl` and
`data/eval/fleurs100/<code>.jsonl`; the tests build those under `tmp_path` and
change into it. `--fixtures` reads the committed `fleurs_mini` trees from the
repository root.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from polyglot_tts.data import cli as data_cli

runner = CliRunner()


def _manifest_row(
    utt_id: str, *, split: str, text: str, lang: str = "pa", path: str = "x.wav"
) -> dict[str, object]:
    return {
        "utt_id": utt_id,
        "lang": lang,
        "source": "fleurs-train",
        "split": split,
        "audio_path": path,
        "sample_rate": 16000,
        "duration_s": 3.0,
        "text": text,
        "text_norm": text.lower(),
        "speaker_id": "0123456789abcdef",
    }


def _eval_item(
    utt_id: str, *, text: str, lang: str = "pa", fleurs_id: int = 1
) -> dict[str, object]:
    return {
        "utt_id": utt_id,
        "lang": lang,
        "fleurs_id": fleurs_id,
        "text": text,
        "text_norm": text.lower(),
        "gt_audio_path": f"data/eval/fleurs100/{lang}/{utt_id}.wav",
        "english": None,
    }


def _write_dataset(
    tmp_path: Path, *, train_text: str, eval_text: str, same_utt_id: bool = False
) -> None:
    processed = tmp_path / "data" / "processed" / "pa"
    eval_dir = tmp_path / "data" / "eval" / "fleurs100"
    processed.mkdir(parents=True)
    eval_dir.mkdir(parents=True)
    train_id = "fleurs_pa_in_train_1"
    val_id = "fleurs_pa_in_train_1" if same_utt_id else "fleurs_pa_in_val_1"
    (processed / "train.jsonl").write_text(
        json.dumps(_manifest_row(train_id, split="train", text=train_text)) + "\n",
        encoding="utf-8",
    )
    (processed / "val.jsonl").write_text(
        json.dumps(_manifest_row(val_id, split="val", text="ਹੋਰ ਵਾਕ")) + "\n", encoding="utf-8"
    )
    (eval_dir / "pa.jsonl").write_text(
        json.dumps(_eval_item("fleurs_pa_in_eval_1", text=eval_text)) + "\n", encoding="utf-8"
    )


def test_eval_sentence_in_train_is_detected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_dataset(tmp_path, train_text="ਇੱਕ ਵਾਕ", eval_text="ਇੱਕ ਵਾਕ")
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(data_cli.app, ["leakage-check"])
    assert result.exit_code == 1, result.output
    assert "fleurs_pa_in_train_1" in result.output
    assert "fleurs_pa_in_eval_1" in result.output
    assert "LEAKAGE 1" in result.output


def test_utt_id_in_two_splits_is_detected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_dataset(tmp_path, train_text="ਪਹਿਲਾ ਵਾਕ", eval_text="ਦੂਜਾ ਵਾਕ", same_utt_id=True)
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(data_cli.app, ["leakage-check"])
    assert result.exit_code == 1, result.output
    assert "fleurs_pa_in_train_1" in result.output
    assert "LEAKAGE 1" in result.output


def test_clean_data_prints_leakage_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_dataset(tmp_path, train_text="ਪਹਿਲਾ ਵਾਕ", eval_text="ਦੂਜਾ ਵਾਕ")
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(data_cli.app, ["leakage-check"])
    assert result.exit_code == 0, result.output
    assert "LEAKAGE 0" in result.output


def test_fixtures_print_leakage_zero() -> None:
    result = runner.invoke(data_cli.app, ["leakage-check", "--fixtures"])
    assert result.exit_code == 0, result.output
    assert "LEAKAGE 0" in result.output


def test_fixtures_ignore_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(data_cli.app, ["leakage-check", "--fixtures"])
    assert result.exit_code == 0, result.output
    assert "LEAKAGE 0" in result.output


def test_full_eval_sentence_in_train_is_detected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_dataset(tmp_path, train_text="ਪਹਿਲਾ ਵਾਕ", eval_text="ਦੂਜਾ ਵਾਕ")
    full_dir = tmp_path / "data" / "eval" / "fleurs_full"
    full_dir.mkdir(parents=True)
    (full_dir / "pa.jsonl").write_text(
        json.dumps(_eval_item("fleurs_pa_in_full_1", text="ਪਹਿਲਾ ਵਾਕ", fleurs_id=9)) + "\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(data_cli.app, ["leakage-check"])
    assert result.exit_code == 1, result.output
    assert "fleurs_full" in result.output
    assert "fleurs_pa_in_full_1" in result.output
    assert "fleurs_pa_in_train_1" in result.output
    assert "LEAKAGE 1" in result.output


def test_full_eval_clean_and_subset_ids_do_not_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_dataset(tmp_path, train_text="ਪਹਿਲਾ ਵਾਕ", eval_text="ਦੂਜਾ ਵਾਕ")
    full_dir = tmp_path / "data" / "eval" / "fleurs_full"
    full_dir.mkdir(parents=True)
    (full_dir / "pa.jsonl").write_text(
        json.dumps(_eval_item("fleurs_pa_in_eval_1", text="ਤੀਜਾ ਵਾਕ", fleurs_id=9))
        + "\n"
        + json.dumps(_eval_item("fleurs_pa_in_full_2", text="ਚੌਥਾ ਵਾਕ", fleurs_id=10))
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(data_cli.app, ["leakage-check"])
    assert result.exit_code == 0, result.output
    assert "LEAKAGE 0" in result.output
