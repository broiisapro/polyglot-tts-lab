"""Budget manifests upload referenced audio and use per-budget cache directories."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from polyglot_tts.cloud.pipeline import build_job_payload


def test_cloud_job_uploads_every_manifest_audio_path_and_budget_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    budget = tmp_path / "data" / "processed" / "uk" / "h10"
    budget.mkdir(parents=True)
    audio_paths = [
        "data/processed/uk/h10/wav/cv_uk_0001.wav",
        "data/processed/uk/h10/wav/cv_uk_0002.wav",
        "data/processed/uk/h10/wav/cv_uk_0003.wav",
    ]
    for relative in audio_paths:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"wav")
    train_rows = [{"utt_id": "cv_uk_0001", "audio_path": audio_paths[0]}]
    val_rows = [
        {"utt_id": "cv_uk_0002", "audio_path": audio_paths[1]},
        {"utt_id": "cv_uk_0003", "audio_path": audio_paths[2]},
        {"utt_id": "cv_uk_0002_dup", "audio_path": audio_paths[1]},
    ]
    (budget / "train.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in train_rows), encoding="utf-8"
    )
    (budget / "val.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in val_rows), encoding="utf-8"
    )

    job = build_job_payload(
        "uk",
        10.0,
        steps=10000,
        provider="modal",
        gpu="A100 40GB",
        cost_usd=11.11,
        scale_config="configs/scale/uk-10h.yaml",
        cloud_model_config="configs/scale/model_cuda.json",
    )
    upload = job["upload"]
    for audio_path in audio_paths:
        assert upload.count(audio_path) == 1, audio_path
    assert "data/cache/uk/h10" in upload
    assert "data/cache/uk" not in upload
    precompute, train, _evaluate = job["commands"]
    for command in (precompute, train):
        index = command.index("--cache-dir") + 1
        assert command[index] == "data/cache/uk/h10"
