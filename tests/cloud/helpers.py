"""Shared local upload-tree fixtures for cloud CLI tests."""

from __future__ import annotations

from pathlib import Path


def prepare_cloud_uploads(root: Path, lang: str, budget: str = "h10") -> None:
    """Create the non-config paths every default cloud job payload uploads."""
    for relative in (
        f"data/processed/{lang}/{budget}/train.jsonl",
        f"data/processed/{lang}/{budget}/val.jsonl",
        f"data/eval/fleurs100/{lang}.jsonl",
        "pyproject.toml",
        "uv.lock",
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8")
    for directory in (
        f"data/cache/{lang}/{budget}",
        "assets/tokenizer",
        f"data/eval/fleurs100/{lang}",
        "src",
    ):
        (root / directory).mkdir(parents=True, exist_ok=True)
