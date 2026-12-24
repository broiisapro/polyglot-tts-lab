"""FLEURS raw_transcription is kept for eval text and glosses."""

from __future__ import annotations

import json
from pathlib import Path

from polyglot_tts.config import EvalConfig, load_language_config
from polyglot_tts.data import fleurs
from polyglot_tts.data.build import build_fleurs_manifests
from polyglot_tts.data.fleurs import read_english_glosses
from polyglot_tts.schemas import EvalItem
from polyglot_tts.text.normalize import normalize_for_eval
from tests.data.fleurs_fixtures import other_test_set, write_fleurs_parquet
from tests.fixtures.synth import sine

PA_CONFIG_PATH = Path("configs/languages/pa.yaml")


def _jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_eval_text_keeps_raw_case_and_punctuation(tmp_path: Path) -> None:
    raw = "Hello, World! Mixed CASE sentence."
    normalized = "hello world mixed case sentence"
    assert raw != normalized
    pa_parquet = write_fleurs_parquet(
        tmp_path / "pa_in" / "test-00000-of-00001.parquet",
        [
            {
                "id": 42,
                "stem": "clip_raw",
                "audio": sine(440.0, 3.0),
                "raw_text": raw,
                "normalized_text": normalized,
            },
            {
                "id": 43,
                "stem": "clip_second",
                "audio": sine(440.0, 3.0),
                "raw_text": "Second, RAW!",
                "normalized_text": "second raw",
            },
        ],
    )
    en_parquet = write_fleurs_parquet(
        tmp_path / "en_us" / "test-00000-of-00001.parquet",
        [
            {
                "id": 42,
                "stem": "en_42",
                "audio": sine(440.0, 3.0),
                "raw_text": "English Raw, Sentence!",
                "normalized_text": "english raw sentence",
                "language": "English",
            },
            {
                "id": 43,
                "stem": "en_43",
                "audio": sine(440.0, 3.0),
                "raw_text": "Another ENGLISH!",
                "normalized_text": "another english",
                "language": "English",
            },
        ],
    )
    lang_config = load_language_config(PA_CONFIG_PATH)
    result = fleurs.fetch_fleurs_subset(
        lang_config,
        out_dir=tmp_path / "fleurs100",
        eval_config=EvalConfig(subset_size=2, seed=1337),
        test_parquet=pa_parquet,
        en_parquet=en_parquet,
    )
    items = [EvalItem.model_validate(row) for row in _jsonl(result.jsonl_path)]
    by_id = {item.fleurs_id: item for item in items}
    assert by_id[42].text == raw
    assert by_id[42].text != normalized
    assert by_id[42].text_norm == normalize_for_eval(raw, "pa")
    assert by_id[42].english == "English Raw, Sentence!"
    assert by_id[43].english == "Another ENGLISH!"
    assert read_english_glosses(en_parquet) == {
        42: "English Raw, Sentence!",
        43: "Another ENGLISH!",
    }


def test_build_text_uses_raw_transcription(tmp_path: Path) -> None:
    raw = "Raw, Text! With CASE."
    rows = [
        {
            "id": 600 + index,
            "stem": f"clip_{index:02d}",
            "audio": sine(440.0, 3.0),
            "raw_text": f"{raw} {index}",
            "normalized_text": f"raw text with case {index}",
        }
        for index in range(2)
    ]
    parquet = write_fleurs_parquet(tmp_path / "train.parquet", rows)
    config = load_language_config(PA_CONFIG_PATH)
    out_dir = tmp_path / "processed"
    result = build_fleurs_manifests(
        config,
        out_dir=out_dir,
        eval_jsonl=other_test_set(tmp_path),
        train_parquet=parquet,
        train_hours=0.01,
    )
    written = [*result.train_rows, *result.val_rows]
    assert len(written) == 2
    for row, index in zip(
        sorted(written, key=lambda item: item.utt_id),
        range(2),
        strict=True,
    ):
        expected_raw = f"{raw} {index}"
        assert row.text == expected_raw
        assert row.text_norm == normalize_for_eval(expected_raw, "pa")
        assert "Raw, Text!" in row.text
        assert "raw text with case" not in row.text
