"""Tests for sentence selection from the eval subset and bench texts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from polyglot_tts.config import load_site_config
from polyglot_tts.schemas import EvalItem
from polyglot_tts.site.sentences import (
    BENCH_SOURCE,
    EVAL_SOURCE,
    load_bench_sentences,
    load_language_sentences,
    select_sentences,
    wanted_count,
)

SITE_CONFIG = Path("configs/site.yaml")


def make_item(utt_id: str, lang: str = "pa") -> EvalItem:
    return EvalItem(
        utt_id=utt_id,
        lang=lang,
        fleurs_id=1,
        text="text",
        text_norm="text",
        gt_audio_path="",
    )


def test_site_config_lists_five_ids_for_every_language() -> None:
    config = load_site_config(SITE_CONFIG)
    assert config.sentences_per_language == 5
    assert len(config.sentence_ids) == 8
    for lang, ids in config.sentence_ids.items():
        assert len(ids) == 5, lang


def test_wanted_count_prefers_override_then_config() -> None:
    config = load_site_config(SITE_CONFIG)
    assert wanted_count(config, "pa") == 5
    assert wanted_count(config, "pa", 2) == 2
    with pytest.raises(ValueError):
        wanted_count(config, "pa", 0)


def test_select_sentences_prefers_listed_ids_in_order() -> None:
    items = [make_item(f"id{i}") for i in range(5)]
    chosen = select_sentences(items, listed=["id3", "id1"], wanted=3)
    assert [item.utt_id for item in chosen] == ["id3", "id1", "id0"]


def test_select_sentences_skips_unknown_ids_and_keeps_subset_order() -> None:
    items = [make_item(f"id{i}") for i in range(4)]
    chosen = select_sentences(items, listed=["pending-1", "pending-2"], wanted=2)
    assert [item.utt_id for item in chosen] == ["id0", "id1"]


def test_select_sentences_errors_when_the_subset_is_too_small() -> None:
    items = [make_item(f"id{i}") for i in range(2)]
    with pytest.raises(ValueError, match="only 2 sentences available"):
        select_sentences(items, wanted=5)


def test_load_language_sentences_reads_the_eval_subset(tmp_path: Path) -> None:
    subset = tmp_path / "eval"
    subset.mkdir()
    (subset / "pa.jsonl").write_text(
        "".join(item.model_dump_json() + "\n" for item in [make_item("id0"), make_item("id1")]),
        encoding="utf-8",
    )
    selected = load_language_sentences("pa", wanted=2, eval_dir=subset)
    assert selected.source == EVAL_SOURCE
    assert [item.utt_id for item in selected.items] == ["id0", "id1"]


def test_load_language_sentences_restricts_to_allowed_ids(tmp_path: Path) -> None:
    subset = tmp_path / "eval"
    subset.mkdir()
    (subset / "pa.jsonl").write_text(
        "".join(
            item.model_dump_json() + "\n"
            for item in [make_item("id0"), make_item("id1"), make_item("id2")]
        ),
        encoding="utf-8",
    )
    selected = load_language_sentences("pa", wanted=2, eval_dir=subset, allowed_ids={"id2", "id1"})
    assert [item.utt_id for item in selected.items] == ["id1", "id2"]


def test_load_language_sentences_falls_back_to_the_bench_texts(tmp_path: Path) -> None:
    selected = load_language_sentences(
        "ta", wanted=5, eval_dir=tmp_path / "missing", bench_path="bench/texts.jsonl"
    )
    assert selected.source == BENCH_SOURCE
    assert len(selected.items) == 5
    assert all(item.lang == "ta" for item in selected.items)
    assert all(item.text for item in selected.items)
    assert all(item.gt_audio_path == "" for item in selected.items)


def test_load_language_sentences_without_bench_needs_the_subset(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no eval subset"):
        load_language_sentences(
            "pa",
            wanted=1,
            eval_dir=tmp_path / "missing",
            allow_bench=False,
        )


def test_load_bench_sentences_skips_other_languages() -> None:
    items = load_bench_sentences("bench/texts.jsonl", "ro")
    assert items
    assert all(item.lang == "ro" for item in items)


def test_site_config_lists_sentences_that_were_evaluated() -> None:
    config = load_site_config(SITE_CONFIG)
    for lang, ids in config.sentence_ids.items():
        rows = Path(f"results/eval/{lang}.utts.jsonl").read_text(encoding="utf-8")
        scored = {json.loads(line)["utt_id"] for line in rows.splitlines() if line.strip()}
        assert len(set(ids)) == len(ids), lang
        assert set(ids) <= scored, lang
