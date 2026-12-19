"""Data statistics (FR-1.6)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from polyglot_tts.data import cli as data_cli
from polyglot_tts.data.stats import collect_stats

runner = CliRunner()


def _write_manifests(tmp_path: Path, *, tokenizer: dict[str, object] | None = None) -> None:
    processed = tmp_path / "data" / "processed" / "pa"
    eval_dir = tmp_path / "data" / "eval" / "fleurs100"
    processed.mkdir(parents=True)
    eval_dir.mkdir(parents=True)
    rows = [
        {
            "utt_id": "fleurs_pa_in_a",
            "lang": "pa",
            "source": "fleurs-train",
            "split": "train",
            "audio_path": "data/processed/pa/wav/fleurs_pa_in_a.wav",
            "sample_rate": 16000,
            "duration_s": 2.0,
            "text": "ਅਕ",
            "text_norm": "ਅਕ",
            "speaker_id": "aaaa",
        },
        {
            "utt_id": "fleurs_pa_in_b",
            "lang": "pa",
            "source": "fleurs-train",
            "split": "val",
            "audio_path": "data/processed/pa/wav/fleurs_pa_in_b.wav",
            "sample_rate": 16000,
            "duration_s": 4.0,
            "text": "ਬਕ",
            "text_norm": "ਬਕ",
            "speaker_id": "bbbb",
        },
    ]
    (processed / "train.jsonl").write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    (processed / "val.jsonl").write_text(json.dumps(rows[1]) + "\n", encoding="utf-8")
    eval_item = {
        "utt_id": "fleurs_pa_in_c",
        "lang": "pa",
        "fleurs_id": 7,
        "text": "ਚਕ",
        "text_norm": "ਚਕ",
        "gt_audio_path": "data/eval/fleurs100/pa/fleurs_pa_in_c.wav",
        "english": None,
    }
    (eval_dir / "pa.jsonl").write_text(json.dumps(eval_item) + "\n", encoding="utf-8")
    if tokenizer is not None:
        tokenizer_path = tmp_path / "assets" / "tokenizer" / "mtl_extended.json"
        tokenizer_path.parent.mkdir(parents=True)
        tokenizer_path.write_text(json.dumps(tokenizer, ensure_ascii=False), encoding="utf-8")


def test_collect_stats_counts_rows_speakers_and_inventory(tmp_path: Path) -> None:
    _write_manifests(tmp_path)
    rows = collect_stats(
        manifest_dir=tmp_path / "data" / "processed",
        eval_dir=tmp_path / "data" / "eval" / "fleurs100",
        tokenizer_path=tmp_path / "assets" / "tokenizer" / "mtl_extended.json",
    )
    assert len(rows) == 1
    stats = rows[0]
    assert stats.lang == "pa"
    assert stats.hours == pytest.approx(6.0 / 3600.0)
    assert stats.clips == 2
    assert stats.speakers == 2
    assert stats.chars == len({"ਅ", "ਕ", "ਬ", "ਚ"})
    assert stats.uncovered is None
    assert stats.format().endswith("uncovered=n/a")


def test_collect_stats_counts_uncovered_characters(tmp_path: Path) -> None:
    _write_manifests(tmp_path, tokenizer={"vocab": {"ਅ": 0, "ਕ": 1, "ਬ": 2}})
    rows = collect_stats(
        manifest_dir=tmp_path / "data" / "processed",
        eval_dir=tmp_path / "data" / "eval" / "fleurs100",
        tokenizer_path=tmp_path / "assets" / "tokenizer" / "mtl_extended.json",
    )
    assert rows[0].uncovered == 1
    assert rows[0].format().endswith("uncovered=1")


def test_collect_stats_without_manifests(tmp_path: Path) -> None:
    assert collect_stats(manifest_dir=tmp_path / "data" / "processed") == []


def test_cli_stats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_manifests(tmp_path)
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(data_cli.app, ["stats"])
    assert result.exit_code == 0, result.output
    assert "pa hours=0.00 clips=2 speakers=2 chars=4 uncovered=n/a" in result.output


def test_cli_stats_without_manifests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(data_cli.app, ["stats"])
    assert result.exit_code == 0, result.output
    assert "no manifests under data/processed" in result.output


def test_collect_stats_requires_exact_single_character_tokens(tmp_path: Path) -> None:
    # `ਚਕ` contains `ਚ`, but only a token equal to `ਚ` itself covers that character.
    _write_manifests(tmp_path, tokenizer={"vocab": {"ਅ": 0, "ਕ": 1, "ਬ": 2, "ਚਕ": 3}})
    rows = collect_stats(
        manifest_dir=tmp_path / "data" / "processed",
        eval_dir=tmp_path / "data" / "eval" / "fleurs100",
        tokenizer_path=tmp_path / "assets" / "tokenizer" / "mtl_extended.json",
    )
    assert rows[0].uncovered == 1


def test_collect_stats_inventory_includes_fleurs_full(tmp_path: Path) -> None:
    _write_manifests(tmp_path)
    full_dir = tmp_path / "data" / "eval" / "fleurs_full"
    full_dir.mkdir(parents=True)
    full_item = {
        "utt_id": "fleurs_pa_in_d",
        "lang": "pa",
        "fleurs_id": 8,
        "text": "ੳਕ",
        "text_norm": "ੳਕ",
        "gt_audio_path": "data/eval/fleurs_full/pa/fleurs_pa_in_d.wav",
        "english": None,
    }
    (full_dir / "pa.jsonl").write_text(
        json.dumps(full_item, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    rows = collect_stats(
        manifest_dir=tmp_path / "data" / "processed",
        eval_dir=tmp_path / "data" / "eval" / "fleurs100",
        tokenizer_path=tmp_path / "assets" / "tokenizer" / "mtl_extended.json",
    )
    assert rows[0].chars == len({"ਅ", "ਕ", "ਬ", "ਚ", "ੳ"})


def test_fleurs_source_fallback_includes_romanian(tmp_path: Path) -> None:
    from polyglot_tts.data.stats import _fleurs_source_langs

    assert "ro" in _fleurs_source_langs(tmp_path / "missing-languages")


def test_collect_stats_lowercases_inventory_to_match_tokenizer_encoding(tmp_path: Path) -> None:
    """Uppercase source text is encoded as lowercase, so stats coverage lowercases too."""
    _write_manifests(tmp_path, tokenizer={"vocab": {"ș": 0, "ț": 1}})
    train_path = tmp_path / "data" / "processed" / "pa" / "train.jsonl"
    val_path = tmp_path / "data" / "processed" / "pa" / "val.jsonl"
    eval_path = tmp_path / "data" / "eval" / "fleurs100" / "pa.jsonl"
    train_row = json.loads(train_path.read_text(encoding="utf-8").splitlines()[0])
    train_row["text"] = "ȘȚ"
    train_row["text_norm"] = "șț"
    train_path.write_text(json.dumps(train_row, ensure_ascii=False) + "\n", encoding="utf-8")
    val_row = json.loads(val_path.read_text(encoding="utf-8").splitlines()[0])
    val_row["text"] = "șț"
    val_row["text_norm"] = "șț"
    val_path.write_text(json.dumps(val_row, ensure_ascii=False) + "\n", encoding="utf-8")
    eval_row = json.loads(eval_path.read_text(encoding="utf-8").splitlines()[0])
    eval_row["text"] = "Ș"
    eval_row["text_norm"] = "ș"
    eval_path.write_text(json.dumps(eval_row, ensure_ascii=False) + "\n", encoding="utf-8")

    rows = collect_stats(
        manifest_dir=tmp_path / "data" / "processed",
        eval_dir=tmp_path / "data" / "eval" / "fleurs100",
        tokenizer_path=tmp_path / "assets" / "tokenizer" / "mtl_extended.json",
    )
    assert rows[0].chars == 2
    assert rows[0].uncovered == 0
    assert rows[0].format().endswith("chars=2 uncovered=0")
