"""Bundled fixture integrity: counts, rates, sizes, schemas and attribution.

The size bounds below are the measured minima for this committed set. FLEURS
pa_in contains only 61 unique sentences with a 2-6 s train clip, and the
smallest 24-clip selection whose train, val and eval sentences are mutually
disjoint is 3.22 MB, above the 3 MB target for the pa directory. Trimming
audio or dropping clips was rejected; the bounds here guard against accidental
fixture growth instead.

FLEURS ships no speaker ids, so every FLEURS row gets a synthetic one:
`speaker_id = sha256(FLEURS_SPEAKER_SALT + utt_id).hexdigest()[:16]`, unique
per clip (each clip is treated as its own speaker).
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from pathlib import Path
from typing import Any, cast

import jiwer
import soundfile as sf

from polyglot_tts.schemas import EvalItem, ManifestRow, MosKey, MosKit, MosRatings
from polyglot_tts.text.normalize import normalize_for_eval
from tests.fixtures.synth import noise, sine, sweep

FIXTURES = Path(__file__).resolve().parent / "fixtures"
MINI = FIXTURES / "fleurs_mini"
PA = MINI / "pa"
VI = MINI / "vi"

PA_MAX_BYTES = 3_300_000
TOTAL_MAX_BYTES = 4_400_000
FLEURS_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
FLEURS_SPEAKER_SALT = "polyglot-tts-lab/fleurs/v1"


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _wav_paths(lang_dir: Path) -> list[Path]:
    return sorted((lang_dir / "wav").glob("*.wav"))


def test_fleurs_mini_pa_audio_layout() -> None:
    paths = _wav_paths(PA)
    assert len(paths) == 24
    for path in paths:
        info = sf.info(path)
        assert info.samplerate == 16000, path
        assert info.channels == 1, path
        assert info.subtype == "PCM_16", path
        assert 2.0 <= info.duration <= 6.0, (path, info.duration)
    total = sum(p.stat().st_size for p in paths)
    assert total <= PA_MAX_BYTES, total


def test_fleurs_mini_pa_manifests() -> None:
    audio_dir = PA / "wav"
    speaker_ids: list[str] = []
    for split, expected in (("train", 16), ("val", 4)):
        rows = [ManifestRow.model_validate(row) for row in _jsonl(PA / f"{split}.jsonl")]
        assert len(rows) == expected
        for row in rows:
            assert row.lang == "pa"
            assert row.source == "fleurs-train"
            assert row.split == split
            assert row.sample_rate == 16000
            assert unicodedata.is_normalized("NFC", row.text)
            assert row.text_norm == normalize_for_eval(row.text, "pa")
            assert row.duration_s >= 2.0
            digest = hashlib.sha256((FLEURS_SPEAKER_SALT + row.utt_id).encode("utf-8")).hexdigest()
            assert row.speaker_id == digest[:16]
            speaker_ids.append(row.speaker_id)
            path = FIXTURES.parent.parent / row.audio_path
            assert path.exists(), row.audio_path
            assert row.utt_id == path.stem
            assert abs(sf.info(path).duration - row.duration_s) < 0.01
    assert len(speaker_ids) == len(set(speaker_ids)) == 20

    items = [EvalItem.model_validate(row) for row in _jsonl(PA / "eval.jsonl")]
    assert len(items) == 4
    for item in items:
        assert item.lang == "pa"
        assert unicodedata.is_normalized("NFC", item.text)
        assert item.text_norm == normalize_for_eval(item.text, "pa")
        path = FIXTURES.parent.parent / item.gt_audio_path
        assert path.exists()
        assert item.fleurs_id >= 0
    assert len({item.utt_id for item in items}) == 4
    assert {item.utt_id for item in items} <= {p.stem for p in audio_dir.glob("*.wav")}


def test_fleurs_mini_pa_sentences_are_disjoint() -> None:
    train = {row["text_norm"] for row in _jsonl(PA / "train.jsonl")}
    val = {row["text_norm"] for row in _jsonl(PA / "val.jsonl")}
    eval_set = {row["text_norm"] for row in _jsonl(PA / "eval.jsonl")}
    assert not train & val
    assert not train & eval_set
    assert not val & eval_set

    utt_ids = [
        row["utt_id"] for name in ("train", "val", "eval") for row in _jsonl(PA / f"{name}.jsonl")
    ]
    assert len(utt_ids) == len(set(utt_ids))


def test_fleurs_mini_vi_audio_and_nfd_pairs() -> None:
    paths = _wav_paths(VI)
    assert len(paths) == 8
    for path in paths:
        info = sf.info(path)
        assert info.samplerate == 16000
        assert info.channels == 1
        assert info.subtype == "PCM_16"

    items = [EvalItem.model_validate(row) for row in _jsonl(VI / "eval.jsonl")]
    assert len(items) == 8
    for item in items:
        assert item.lang == "vi"
        assert unicodedata.is_normalized("NFC", item.text)
        assert item.text_norm == normalize_for_eval(item.text, "vi")
        assert (FIXTURES.parent.parent / item.gt_audio_path).exists()

    pairs = json.loads((VI / "nfd_pairs.json").read_text(encoding="utf-8"))
    assert {pair["utt_id"] for pair in pairs} == {item.utt_id for item in items}
    for pair in pairs:
        assert unicodedata.is_normalized("NFC", pair["nfc"])
        assert unicodedata.is_normalized("NFD", pair["nfd"])
        assert pair["nfc"] != pair["nfd"]
        assert normalize_for_eval(pair["nfc"], "vi") == normalize_for_eval(pair["nfd"], "vi")


def _recorded_set(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["backend"] == "recorded"
    assert payload["language_forced"] is True
    return cast(dict[str, Any], payload)


def test_recorded_asr_fleur_sets_cover_every_fixture_clip() -> None:
    pa = _recorded_set(FIXTURES / "recorded_asr/fleurs_mini_pa.json")
    assert pa["model"] == "mlx-community/whisper-large-v3-mlx"
    pa_ids = {
        row["utt_id"] for name in ("train", "val", "eval") for row in _jsonl(PA / f"{name}.jsonl")
    }
    assert set(pa["entries"]) == {f"gt/{utt_id}" for utt_id in pa_ids}
    assert {entry["language"] for entry in pa["entries"].values()} == {"pa"}
    assert all(entry["text"].strip() for entry in pa["entries"].values())

    vi = _recorded_set(FIXTURES / "recorded_asr/fleurs_mini_vi.json")
    vi_ids = {row["utt_id"] for row in _jsonl(VI / "eval.jsonl")}
    assert set(vi["entries"]) == {f"gt/{utt_id}" for utt_id in vi_ids}
    assert {entry["language"] for entry in vi["entries"].values()} == {"vi"}


def test_recorded_asr_fake_set_is_poor_base_and_close_ft() -> None:
    payload = _recorded_set(FIXTURES / "recorded_asr/fake.json")
    assert payload["model"] == "synthetic"
    references = {row["utt_id"]: row["text_norm"] for row in _jsonl(PA / "eval.jsonl")}

    for utt_id, reference in references.items():
        base = payload["entries"][f"base/{utt_id}"]
        ft = payload["entries"][f"ft/{utt_id}"]
        assert base["language"] == ft["language"] == "pa"
        base_norm = normalize_for_eval(base["text"], "pa")
        ft_norm = normalize_for_eval(ft["text"], "pa")
        base_cer = jiwer.cer(reference, base_norm)
        ft_cer = jiwer.cer(reference, ft_norm)
        assert ft_cer < base_cer, (utt_id, ft_cer, base_cer)
        assert ft_cer <= 0.25, (utt_id, ft_cer)
        assert base_cer >= 0.4, (utt_id, base_cer)


def test_mos_fixture_kit_key_and_raters() -> None:
    kit = MosKit.model_validate(json.loads((FIXTURES / "mos/kit/kit.json").read_text()))
    assert kit.kit_id == "fixture"
    assert kit.lang == "pa"
    assert len(kit.items) == 6
    audio_names = {item.audio for item in kit.items}
    assert len(audio_names) == 6
    for item in kit.items:
        assert (FIXTURES / "mos/kit" / item.audio).exists()
        assert item.text

    key = MosKey.model_validate(json.loads((FIXTURES / "mos/kit/key.json").read_text())).root
    assert {item.item_id for item in kit.items} == set(key)
    systems = [entry.system for entry in key.values()]
    assert sorted(systems) == ["base", "base", "ft", "ft", "gt", "gt"]

    rating_files = sorted(FIXTURES.glob("mos/ratings_r*.json"))
    assert len(rating_files) == 5
    kept, excluded = 0, 0
    for path in rating_files:
        ratings = MosRatings.model_validate(json.loads(path.read_text()))
        assert ratings.kit_id == "fixture"
        assert ratings.lang == "pa"
        assert {r.item_id for r in ratings.ratings} == set(key)
        gt_scores = [r.score for r in ratings.ratings if key[r.item_id].system == "gt"]
        gt_mean = sum(gt_scores) / len(gt_scores)
        if not ratings.native or gt_mean < 3.0:
            excluded += 1
        else:
            kept += 1
    assert (kept, excluded) == (4, 1)


def test_synth_generators_are_deterministic() -> None:
    tone = sine(440.0, 0.5)
    assert tone.sample_rate == 16000
    assert tone.samples.shape == (8000,)
    assert tone.samples.dtype.name == "float32"
    assert abs(float(abs(tone.samples).max()) - 0.5) < 1e-3
    assert (sine(440.0, 0.5).samples == tone.samples).all()

    chirp = sweep(100.0, 4000.0, 0.25, sample_rate=24000)
    assert chirp.sample_rate == 24000
    assert chirp.samples.shape == (6000,)
    assert (sweep(100.0, 4000.0, 0.25, sample_rate=24000).samples == chirp.samples).all()

    first = noise(0.1, seed=1337)
    second = noise(0.1, seed=1337)
    other = noise(0.1, seed=7)
    assert first.samples.shape == (1600,)
    assert (first.samples == second.samples).all()
    assert not (first.samples == other.samples).all()
    assert float(abs(first.samples).max()) <= 0.5 + 1e-6


def test_attribution_covers_every_included_fleurs_id() -> None:
    text = (FIXTURES / "ATTRIBUTION.txt").read_text(encoding="utf-8")
    assert FLEURS_REVISION in text
    assert "CC-BY-4.0" in text
    assert "https://huggingface.co/datasets/google/fleurs" in text
    assert "Conneau" in text
    for row in _jsonl(PA / "eval.jsonl") + _jsonl(VI / "eval.jsonl"):
        assert isinstance(row["fleurs_id"], int)
        assert str(row["fleurs_id"]) in text


def test_fixtures_total_size() -> None:
    total = sum(
        path.stat().st_size
        for path in FIXTURES.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    )
    assert total <= TOTAL_MAX_BYTES, total
