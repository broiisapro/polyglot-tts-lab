"""Precompute caches: shard layout, freshness and reference-clip selection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from polyglot_tts.audio import load_audio
from polyglot_tts.schemas import ManifestRow
from polyglot_tts.train import precompute
from polyglot_tts.train.dataset import load_sample, sample_path

FIXTURE_WAV = (
    Path(__file__).resolve().parents[1]
    / "fixtures/fleurs_mini/pa/wav/fleurs_pa_in_17845654529382700574.wav"
)
OTHER_WAV = (
    Path(__file__).resolve().parents[1]
    / "fixtures/fleurs_mini/pa/wav/fleurs_pa_in_744874241053291631.wav"
)


class FakeS3Tokenizer:
    def forward(
        self, wavs: list[Any], max_len: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lengths = [max(1, len(np.asarray(wav)) // 640) for wav in wavs]
        if max_len is not None:
            lengths = [min(length, max_len) for length in lengths]
        width = max(lengths)
        tokens = torch.zeros((len(wavs), width), dtype=torch.int64)
        for index, length in enumerate(lengths):
            tokens[index, :length] = torch.arange(length) % 100
        return tokens, torch.tensor(lengths)


class FakeVoiceEncoder:
    def embeds_from_wavs(self, wavs: list[Any], sample_rate: int) -> np.ndarray[Any, Any]:
        return np.stack(
            [np.full(256, float(np.abs(np.asarray(wav)).mean()), dtype=np.float32) for wav in wavs]
        )


class FakeBundle:
    def __init__(self) -> None:
        self.s3gen = type("S3Gen", (), {"tokenizer": FakeS3Tokenizer()})()
        self.ve = FakeVoiceEncoder()


def make_row(utt_id: str, speaker_id: str, audio_path: Path) -> ManifestRow:
    return ManifestRow(
        utt_id=utt_id,
        lang="pa",
        source="fleurs-train",
        split="train",
        audio_path=str(audio_path),
        sample_rate=16000,
        duration_s=2.9,
        text="ਜਾਂਚ ਲਈ",
        text_norm="ਜਾਂਚ ਲਈ",
        speaker_id=speaker_id,
    )


def write_manifest(path: Path, rows: list[ManifestRow]) -> None:
    path.write_text("\n".join(row.model_dump_json() for row in rows) + "\n", encoding="utf-8")


def make_manifest(tmp_path: Path, n_rows: int = 3) -> Path:
    rows = [
        make_row(f"utt_{index}", "s1" if index < 2 else "s2", FIXTURE_WAV)
        for index in range(n_rows)
    ]
    rows[1] = make_row("utt_1", "s1", OTHER_WAV)
    path = tmp_path / "train.jsonl"
    write_manifest(path, rows)
    return path


def test_precompute_writes_shards_and_meta(tmp_path: Path) -> None:
    manifest = make_manifest(tmp_path)
    summary = precompute.precompute_language(
        FakeBundle(), [manifest], tmp_path / "cache", base_revision="rev1"
    )
    assert summary.rebuilt is True
    assert summary.n_utts == 3
    assert summary.lang == "pa"

    for index in range(3):
        path = sample_path(tmp_path / "cache", f"utt_{index}")
        assert path.is_file()
        sample = load_sample(path)
        assert sample.utt_id == f"utt_{index}"
        assert sample.text == "ਜਾਂਚ ਲਈ"
        assert sample.speech_tokens.numel() > 0
        assert sample.speaker_emb.shape == (1, 256)
        assert 0 < sample.cond_prompt_tokens.numel() <= precompute.COND_PROMPT_TOKENS

    meta = precompute.read_cache_meta(tmp_path / "cache")
    assert meta is not None
    assert meta["base_revision"] == "rev1"
    assert meta["manifest_sha256"] == summary.manifest_sha256
    assert meta["n_utts"] == 3


def test_fresh_cache_is_reused(tmp_path: Path) -> None:
    manifest = make_manifest(tmp_path)
    cache = tmp_path / "cache"
    first = precompute.precompute_language(FakeBundle(), [manifest], cache, base_revision="rev1")
    second = precompute.precompute_language(FakeBundle(), [manifest], cache, base_revision="rev1")
    assert second.rebuilt is False
    assert second.manifest_sha256 == first.manifest_sha256
    assert precompute.cache_is_fresh(cache, first.manifest_sha256, "rev1", 3) is True


def test_stale_cache_rebuilds_when_manifest_changes(tmp_path: Path) -> None:
    manifest = make_manifest(tmp_path)
    cache = tmp_path / "cache"
    first = precompute.precompute_language(FakeBundle(), [manifest], cache, base_revision="rev1")
    rows = [make_row(f"utt_{index}", "s1", FIXTURE_WAV) for index in range(4)]
    write_manifest(manifest, rows)
    second = precompute.precompute_language(FakeBundle(), [manifest], cache, base_revision="rev1")
    assert second.rebuilt is True
    assert second.manifest_sha256 != first.manifest_sha256
    assert second.n_utts == 4
    assert sample_path(cache, "utt_3").is_file()


def test_cache_is_stale_on_revision_change(tmp_path: Path) -> None:
    manifest = make_manifest(tmp_path)
    cache = tmp_path / "cache"
    summary = precompute.precompute_language(FakeBundle(), [manifest], cache, base_revision="rev1")
    assert precompute.cache_is_fresh(cache, summary.manifest_sha256, "rev2", 3) is False


def test_reference_row_prefers_another_clip_of_the_speaker(tmp_path: Path) -> None:
    manifest = make_manifest(tmp_path)
    from polyglot_tts.train.dataset import load_manifest

    rows = load_manifest(manifest)
    by_speaker: dict[str, list[ManifestRow]] = {}
    for row in rows:
        by_speaker.setdefault(row.speaker_id, []).append(row)

    reference = precompute.reference_row(rows[0], by_speaker)
    assert reference.speaker_id == "s1"
    assert reference.utt_id != rows[0].utt_id
    assert precompute.reference_row(rows[2], by_speaker).utt_id == rows[2].utt_id


def test_reference_clip_is_used_for_the_prompt(tmp_path: Path) -> None:
    manifest = make_manifest(tmp_path)
    summary = precompute.precompute_language(
        FakeBundle(), [manifest], tmp_path / "cache", base_revision="rev1"
    )
    assert summary.rebuilt is True
    sample_0 = load_sample(sample_path(tmp_path / "cache", "utt_0"))
    sample_1 = load_sample(sample_path(tmp_path / "cache", "utt_1"))
    assert not torch.equal(sample_0.speaker_emb, sample_1.speaker_emb)
    other_samples = load_audio(str(OTHER_WAV), target_sr=16000).samples
    assert sample_0.speaker_emb[0, 0].item() == pytest.approx(
        float(np.abs(other_samples).mean()), abs=1e-6
    )


def test_cache_meta_json_is_written(tmp_path: Path) -> None:
    manifest = make_manifest(tmp_path)
    cache = tmp_path / "cache"
    precompute.precompute_language(FakeBundle(), [manifest], cache, base_revision="rev1")
    data = json.loads((cache / precompute.CACHE_META_FILE).read_text(encoding="utf-8"))
    assert data["sample_rate"] == 16000
    assert data["cond_prompt_tokens"] == 150
