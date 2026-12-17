"""Verify the built site (FR-1.26).

`ptl site check` fails when a file the page references is missing, when any
referenced file is 200 KiB or larger, or when the page pulls a script or
stylesheet from an external host. It derives the grid dimensions from the
referenced clip paths, so `SITE OK 8x2x5` describes what the page actually
plays.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DIST_DIR = Path("site/dist")
MAX_ASSET_BYTES = 200 * 1024
REFERENCE_RE = re.compile(r'(?:src|href)="([^"]+)"')
EXTERNAL_ASSET_RE = re.compile(
    r"<(?:script|link)\b[^>]*(?:src|href)=[\"'](?:https?:)?//", re.IGNORECASE
)
AUDIO_REFERENCE_RE = re.compile(r"^audio/(?P<lang>[^/]+)/(?P<system>[^/]+)/(?P<name>[^/]+\.mp3)$")
SKIPPED_PREFIXES = ("http://", "https://", "//", "#", "mailto:", "tel:", "data:")
EMPTY_PAGE_RE = re.compile(r'<meta\s+name="ptl-empty"\s+content="true"\s*/?>', re.IGNORECASE)
NO_AUDIO_PAGE_RE = re.compile(r'<meta\s+name="ptl-no-audio"\s+content="true"\s*/?>', re.IGNORECASE)


@dataclass(frozen=True)
class CheckResult:
    """The outcome of one `ptl site check` run."""

    ok: bool
    grid: str
    problems: list[str]


def _is_external(reference: str) -> bool:
    return reference.startswith(SKIPPED_PREFIXES)


def check_site(out: str | Path = DEFAULT_DIST_DIR) -> CheckResult:
    """Check every file the built index references; return the grid size."""
    out = Path(out)
    index = out / "index.html"
    if not index.is_file():
        return CheckResult(ok=False, grid="0x0x0", problems=["index.html is missing"])
    html = index.read_text(encoding="utf-8")
    empty_page = EMPTY_PAGE_RE.search(html) is not None or NO_AUDIO_PAGE_RE.search(html) is not None
    problems: list[str] = []
    dimensions: dict[str, dict[str, int]] = {}
    resolved_out = out.resolve()
    for reference in REFERENCE_RE.findall(html):
        if _is_external(reference):
            continue
        target = (out / reference).resolve()
        if not target.is_relative_to(resolved_out):
            problems.append(f"reference escapes the output directory: {reference}")
            continue
        if not target.is_file():
            problems.append(f"missing file: {reference}")
            continue
        size = target.stat().st_size
        if size >= MAX_ASSET_BYTES:
            problems.append(
                f"oversized file: {reference} is {size} bytes (limit {MAX_ASSET_BYTES})"
            )
        match = AUDIO_REFERENCE_RE.match(reference)
        if match is not None:
            per_system = dimensions.setdefault(match["lang"], {})
            per_system[match["system"]] = per_system.get(match["system"], 0) + 1
    if EXTERNAL_ASSET_RE.search(html):
        problems.append("the page loads a script or stylesheet from an external host")
    grid = _grid_size(dimensions, problems, empty=empty_page)
    return CheckResult(ok=not problems, grid=grid, problems=problems)


def _grid_size(
    dimensions: dict[str, dict[str, int]], problems: list[str], *, empty: bool = False
) -> str:
    if empty and dimensions:
        problems.append("empty-state page references audio clips")
    if not dimensions:
        if empty:
            return "0x0x0"
        problems.append("no audio clips are referenced by index.html")
        return "0x0x0"
    systems = sorted({system for counts in dimensions.values() for system in counts})
    languages = sorted(dimensions)
    counts: set[int] = set()
    for lang in languages:
        per_system = dimensions[lang]
        if sorted(per_system) != ["base", "ft"]:
            problems.append(
                f"{lang} references systems {sorted(per_system)} instead of base and ft"
            )
            continue
        values = set(per_system.values())
        if len(values) != 1:
            problems.append(f"{lang} has unequal base and ft clip counts: {per_system}")
            continue
        counts.add(per_system["base"])
    if len(counts) != 1:
        problems.append(f"languages reference different sentence counts: {sorted(counts)}")
        sentenced = min(counts) if counts else 0
    else:
        sentenced = counts.pop() if counts else 0
    return f"{len(languages)}x{len(systems)}x{sentenced}"
