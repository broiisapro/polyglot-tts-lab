"""FLEURS validation groups whole sentence ids so val text is disjoint from train."""

from __future__ import annotations

from pathlib import Path

from polyglot_tts.config import load_language_config
from polyglot_tts.data.build import build_fleurs_manifests
from polyglot_tts.text.normalize import normalize_for_eval
from tests.data.fleurs_fixtures import other_test_set, write_fleurs_parquet
from tests.fixtures.synth import sine

PA_CONFIG_PATH = Path("configs/languages/pa.yaml")


def test_val_keeps_whole_sentence_groups_disjoint_from_train(tmp_path: Path) -> None:
    rows = []
    for sentence in range(12):
        for speaker in range(3):
            rows.append(
                {
                    "id": 7000 + sentence,
                    "stem": f"s{sentence:02d}_spk{speaker}",
                    "audio": sine(440.0, 3.0),
                    "text": f"ਵਾਕ ਨੰਬਰ {sentence} ਬੋਲਣ ਲਈ",
                }
            )
    parquet = write_fleurs_parquet(tmp_path / "train.parquet", rows)
    config = load_language_config(PA_CONFIG_PATH)
    result = build_fleurs_manifests(
        config,
        out_dir=tmp_path / "out",
        eval_jsonl=other_test_set(tmp_path),
        train_parquet=parquet,
    )
    val_ids = {row.utt_id for row in result.val_rows}
    train_ids = {row.utt_id for row in result.train_rows}
    assert len(val_ids) >= 20
    assert len(train_ids) > 0
    assert val_ids.isdisjoint(train_ids)
    sentence_by_utt = {f"fleurs_pa_in_{row['stem']}": int(str(row["id"])) for row in rows}
    val_sentences = {sentence_by_utt[utt_id] for utt_id in val_ids}
    # Every selected validation sentence contributes all three speaker clips.
    for sentence in val_sentences:
        assert len([row for row in result.val_rows if sentence_by_utt[row.utt_id] == sentence]) == 3
    val_norms = {normalize_for_eval(row.text, "pa") for row in result.val_rows}
    train_norms = {normalize_for_eval(row.text, "pa") for row in result.train_rows}
    assert val_norms.isdisjoint(train_norms)
