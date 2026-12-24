"""The search for test sentences in training data finds planted ones."""

from __future__ import annotations

import json
from pathlib import Path

from tests.e2e import overlap
from tests.e2e.rescore import load_references


def test_planted_copies_are_counted(tmp_path: Path) -> None:
    exact, near, longer, *_ = load_references(overlap.REFERENCES)["ro"].values()
    changed = near[:40] + "xyz" + near[43:]
    training = [exact.upper(), changed, f"{longer} {longer}", "Un text care nu seamănă."]
    path = tmp_path / "ro" / "train.jsonl"
    path.parent.mkdir()
    path.write_text("".join(json.dumps({"text": t}) + "\n" for t in training), encoding="utf-8")

    line = overlap.check_manifest("ro", path)

    assert "4 clips, exact 1, inside a longer one 2, 90% or more 2" in line


def test_similarity_is_one_minus_the_share_of_edits() -> None:
    assert overlap.similarity("abcdefghij", "abcdefghix") == 0.9
    assert overlap.closest(["abcd"], ["abcdefghij"]) == [0.0]
