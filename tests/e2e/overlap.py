"""Look for test sentences, or nearly the same ones, in the training data.

    uv run python -m tests.e2e.overlap data/processed

`ptl data leakage-check` finds exact matches only. This compares every test
sentence with every training and validation sentence by edit distance.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tests.e2e.rescore import LANGS, clean, edits, load_references, read_rows

REFERENCES = Path(__file__).with_name("fleurs_references.jsonl")


def similarity(a: str, b: str) -> float:
    """1 for the same text, 0 for nothing in common."""
    longest = max(len(a), len(b))
    return 1 - edits(a, b) / longest if longest else 1.0


def closest(tests: Iterable[str], others: Iterable[str], floor: float = 0.6) -> list[float]:
    """For each test sentence, how similar the most similar other sentence is.

    Pairs whose lengths alone keep them below `floor` count as 0.
    """
    unique = set(others)
    found = []
    for test in tests:
        best = 0.0
        for other in unique:
            if min(len(test), len(other)) >= floor * max(len(test), len(other)):
                best = max(best, similarity(test, other))
        found.append(best)
    return found


def check_manifest(lang: str, path: Path) -> str:
    """One line with the matches between a manifest and the test sentences."""
    tests = [clean(text, lang) for text in load_references(REFERENCES)[lang].values()]
    others = [clean(row["text"], lang) for row in read_rows(path)]
    scores = closest(tests, others)
    part_of = sum(any(test in other for other in others) for test in tests)
    return (
        f"{lang} {path.parent.name}/{path.name}: {len(others)} clips, "
        f"exact {sum(score == 1 for score in scores)}, inside a longer one {part_of}, "
        f"90% or more {sum(score >= 0.9 for score in scores)}, "
        f"70% or more {sum(score >= 0.7 for score in scores)}, closest {max(scores):.0%}"
    )


def main(processed: Path) -> None:
    jobs = [
        (lang, path)
        for lang in LANGS
        for path in sorted((processed / lang).glob("**/*.jsonl"))
        if path.stem in ("train", "val")
    ]
    with ProcessPoolExecutor(4) as pool:
        for line in pool.map(check_manifest, *zip(*jobs, strict=True)):
            print(line, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
