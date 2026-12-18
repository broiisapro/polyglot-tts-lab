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
SECTION_RE = re.compile(
    r'<section\b[^>]*\bid="(?P<id>[^"]+)"[^>]*>(?P<body>.*?)</section>',
    re.DOTALL | re.IGNORECASE,
)
DIALOGUE_REFERENCE_RE = re.compile(r'src="(audio/dialogue/[^"]+\.mp3)"')
CIRCLE_RE = re.compile(r"<circle\b[^>]*>", re.IGNORECASE)
DATA_SOURCE_RE = re.compile(r'\bdata-source="([^"]*)"')
SCALING_SOURCE_RE = re.compile(r"^(?:eval/[a-z]{2}\.json|scaling/[a-z]{2}-[0-9.]+h\.json)$")
MOS_SYSTEM_LABEL_RE = re.compile(r"\b(?:gt|base|ft)\b")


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
    _check_optional_sections(html, out, problems)
    _check_mos_pages(out, problems)
    grid = _grid_size(dimensions, problems, empty=empty_page)
    return CheckResult(ok=not problems, grid=grid, problems=problems)


def _check_optional_sections(html: str, out: Path, problems: list[str]) -> None:
    """Validate the optional Phase 2 and 3 sections when they are present."""
    sections = {match.group("id"): match.group("body") for match in SECTION_RE.finditer(html)}
    for section_id, label in (("codeswitch", "code-switch"), ("watermark", "watermark")):
        body = sections.get(section_id)
        if body is None:
            continue
        tbody = re.search(r"<tbody\b[^>]*>(.*?)</tbody>", body, re.DOTALL | re.IGNORECASE)
        if tbody is None or not re.search(r"<tr\b", tbody.group(1), re.IGNORECASE):
            problems.append(f"{label} table is empty")
        elif "<td" not in tbody.group(1):
            problems.append(f"{label} table is empty")

    dialogue_dir = out / "audio" / "dialogue"
    dialogue_files = (
        sorted(candidate for candidate in dialogue_dir.glob("*.mp3") if candidate.is_file())
        if dialogue_dir.is_dir()
        else []
    )
    references = DIALOGUE_REFERENCE_RE.findall(html)
    reference_names = {reference.rsplit("/", 1)[-1] for reference in references}
    file_names = {path.name for path in dialogue_files}
    if "dialogue" in sections:
        if not references:
            problems.append("dialogue section references no clips")
        if len(references) != len(dialogue_files):
            problems.append(
                f"dialogue clip references ({len(references)}) do not match files "
                f"({len(dialogue_files)})"
            )
        missing_dialogue = sorted(reference_names - file_names)
        if missing_dialogue:
            problems.append(f"dialogue references missing files: {', '.join(missing_dialogue)}")
        unreferenced = sorted(file_names - reference_names)
        if unreferenced:
            problems.append(f"dialogue files not referenced: {', '.join(unreferenced)}")
    elif dialogue_files:
        problems.append(
            f"dialogue files exist ({len(dialogue_files)}) but index.html has no dialogue section"
        )
    for path in dialogue_files:
        size = path.stat().st_size
        if size >= MAX_ASSET_BYTES:
            problems.append(
                f"oversized dialogue clip: audio/dialogue/{path.name} is {size} bytes "
                f"(limit {MAX_ASSET_BYTES})"
            )

    scaling_body = sections.get("scaling")
    if scaling_body is not None:
        circles = CIRCLE_RE.findall(scaling_body)
        if not circles:
            problems.append("scaling chart has no points")
        for index, circle in enumerate(circles, 1):
            source = DATA_SOURCE_RE.search(circle)
            if source is None or not source.group(1).strip():
                problems.append(f"scaling point {index} does not cite its source file")
            elif not SCALING_SOURCE_RE.match(source.group(1)):
                problems.append(
                    f"scaling point {index} has an invalid source citation: {source.group(1)!r}"
                )
        if "<polyline" not in scaling_body:
            problems.append("scaling chart has no polyline")

    benchmarks_body = sections.get("benchmarks")
    if benchmarks_body is not None:
        tables = re.findall(
            r"<table\b[^>]*>(.*?)</table>", benchmarks_body, re.DOTALL | re.IGNORECASE
        )
        for table in tables:
            tbody = re.search(r"<tbody\b[^>]*>(.*?)</tbody>", table, re.DOTALL | re.IGNORECASE)
            if tbody is None or not re.search(r"<tr\b", tbody.group(1), re.IGNORECASE):
                problems.append("benchmarks table is empty")


def _check_mos_pages(out: Path, problems: list[str]) -> None:
    """Validate committed MOS rater pages in the built site."""
    mos_root = out / "mos"
    if not mos_root.is_dir():
        return
    for key_path in sorted(mos_root.rglob("key.json")):
        problems.append(f"MOS rater pages must not contain key.json: {key_path.relative_to(out)}")
    kit_dirs = sorted(path for path in mos_root.iterdir() if path.is_dir())
    if not kit_dirs:
        problems.append("MOS pages directory has no kit directories")
    for kit_dir in kit_dirs:
        index = kit_dir / "index.html"
        script = kit_dir / "rater.js"
        if not index.is_file():
            problems.append(f"MOS kit {kit_dir.name} is missing index.html")
        if not script.is_file():
            problems.append(f"MOS kit {kit_dir.name} is missing rater.js")
        for path in sorted(candidate for candidate in kit_dir.rglob("*") if candidate.is_file()):
            if path.name == "key.json":
                continue
            if path.suffix.lower() in (".html", ".htm", ".js", ".json", ".css", ".txt", ".md"):
                text = path.read_text(encoding="utf-8", errors="replace")
                match = MOS_SYSTEM_LABEL_RE.search(text)
                if match is not None:
                    problems.append(
                        f"MOS rater page {path.relative_to(out)} leaks system label "
                        f"{match.group(0)!r}"
                    )
        if index.is_file():
            html_text = index.read_text(encoding="utf-8")
            for audio in re.findall(r'"audio":\s*"([^"]+)"', html_text):
                if not (kit_dir / audio).is_file():
                    problems.append(f"MOS kit {kit_dir.name} is missing clip {audio}")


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
