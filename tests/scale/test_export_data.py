"""Export a processed-language data bundle and round-trip it through a zip."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from polyglot_tts.cli import app as root_app


def _write_language_tree(root: Path) -> list[str]:
    lang_dir = root / "data" / "processed" / "uk"
    (lang_dir / "wav").mkdir(parents=True)
    (lang_dir / "h1" / "wav").mkdir(parents=True)
    for name in ("a.wav", "b.wav", "c.wav", "unused.wav"):
        (lang_dir / "wav" / name).write_bytes(f"audio-{name}".encode())
    (lang_dir / "h1" / "wav" / "d.wav").write_bytes(b"audio-d.wav")
    rows = {
        "train.jsonl": [
            {
                "utt_id": "u1",
                "lang": "uk",
                "split": "train",
                "audio_path": "data/processed/uk/wav/a.wav",
            }
        ],
        "val.jsonl": [
            {
                "utt_id": "u2",
                "lang": "uk",
                "split": "val",
                "audio_path": "data/processed/uk/wav/b.wav",
            }
        ],
        "h1/train.jsonl": [
            {
                "utt_id": "u3",
                "lang": "uk",
                "split": "train",
                "audio_path": "data/processed/uk/wav/c.wav",
            },
            {
                "utt_id": "u4",
                "lang": "uk",
                "split": "train",
                "audio_path": "data/processed/uk/h1/wav/d.wav",
            },
            {
                "utt_id": "u1",
                "lang": "uk",
                "split": "train",
                "audio_path": "data/processed/uk/wav/a.wav",
            },
        ],
    }
    for relative, entries in rows.items():
        path = lang_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in entries),
            encoding="utf-8",
        )
    (lang_dir / "available_hours.json").write_text(
        json.dumps({"lang": "uk", "available_hours": 1.5, "source": "cv"}) + "\n",
        encoding="utf-8",
    )
    return [
        "data/processed/uk/train.jsonl",
        "data/processed/uk/val.jsonl",
        "data/processed/uk/h1/train.jsonl",
        "data/processed/uk/available_hours.json",
        "data/processed/uk/wav/a.wav",
        "data/processed/uk/wav/b.wav",
        "data/processed/uk/wav/c.wav",
        "data/processed/uk/h1/wav/d.wav",
    ]


def test_export_data_packs_manifests_sidecar_and_referenced_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    expected = _write_language_tree(tmp_path)
    out = tmp_path / "exports" / "uk-data.zip"
    result = CliRunner().invoke(
        root_app, ["scale", "export-data", "--lang", "uk", "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert out.is_file()
    with zipfile.ZipFile(out) as archive:
        names = sorted(archive.namelist())
        assert names == sorted(expected)
        assert "data/processed/uk/wav/unused.wav" not in names
        assert archive.read("data/processed/uk/wav/a.wav") == b"audio-a.wav"
        assert archive.read("data/processed/uk/h1/wav/d.wav") == b"audio-d.wav"

    extracted = tmp_path / "roundtrip"
    extracted.mkdir()
    with zipfile.ZipFile(out) as archive:
        archive.extractall(extracted)
    out2 = tmp_path / "uk-data-2.zip"
    monkeypatch.chdir(extracted)
    result2 = CliRunner().invoke(
        root_app, ["scale", "export-data", "--lang", "uk", "--out", str(out2)]
    )
    assert result2.exit_code == 0, result2.output
    with zipfile.ZipFile(out) as first, zipfile.ZipFile(out2) as second:
        assert sorted(first.namelist()) == sorted(second.namelist())
        for name in first.namelist():
            assert first.read(name) == second.read(name)


def test_export_data_requires_existing_processed_language(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "missing.zip"
    result = CliRunner().invoke(
        root_app, ["scale", "export-data", "--lang", "uk", "--out", str(out)]
    )
    assert result.exit_code != 0
    assert not out.exists()
