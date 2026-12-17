"""Review-kit CSV generation and import for code-switch sets (FR-2.4).

Each code-switch language ships a `review-<code>.csv` next to the JSONL set.
A native reviewer fills `natural`, `spelling_ok` and `spans_ok` with yes/no,
their `reviewer` id and free-text `notes` for anything that needs a change.
`apply_review_csv` promotes a row to `status: reviewed` only when all three
checks are `yes` and a reviewer id is present; a row where any check is `no`
is moved back to `needs_review` with `reviewer` cleared, so a later rejection
downgrades a previously reviewed row. The JSONL text column is cross-checked so a wrong-language or
edited CSV is refused instead of silently rewriting sentences.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from polyglot_tts.eval.codeswitch import CodeSwitchRow, load_codeswitch_set

REVIEW_FIELDS = ("utt_id", "text", "natural", "spelling_ok", "spans_ok", "reviewer", "notes")
CHECK_FIELDS = ("natural", "spelling_ok", "spans_ok")
YES = "yes"
NO = "no"


@dataclass(frozen=True)
class ImportSummary:
    """Outcome of applying one review CSV to a code-switch set."""

    lang: str
    reviewed: int
    remaining: int
    changed: int


def render_review_csv(rows: Sequence[CodeSwitchRow]) -> str:
    """The blank review CSV for a set, with stable headers and row order."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(REVIEW_FIELDS), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                "utt_id": row.utt_id,
                "text": row.text,
                "natural": "",
                "spelling_ok": "",
                "spans_ok": "",
                "reviewer": "",
                "notes": "",
            }
        )
    return buffer.getvalue()


def write_review_csv(rows: Sequence[CodeSwitchRow], path: str | Path) -> Path:
    """Write the blank review CSV for `rows`; returns the path."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_review_csv(rows), encoding="utf-8")
    return out


def apply_review_csv(
    rows: Sequence[CodeSwitchRow], csv_text: str, *, lang: str
) -> tuple[list[CodeSwitchRow], ImportSummary]:
    """Apply a filled review CSV to set rows without touching the files."""
    reader = csv.DictReader(io.StringIO(csv_text))
    fields = list(reader.fieldnames or [])
    if len(fields) != len(REVIEW_FIELDS) or set(fields) != set(REVIEW_FIELDS):
        raise ValueError(
            f"review CSV header must be exactly {','.join(REVIEW_FIELDS)}; "
            f"got {','.join(fields) or 'nothing'}"
        )
    by_id = {row.utt_id: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("code-switch set has duplicate utt_id values")
    updates: dict[str, CodeSwitchRow] = {}
    for line_number, raw in enumerate(reader, 2):
        if None in raw or any(raw.get(field) is None for field in REVIEW_FIELDS):
            raise ValueError(f"CSV line {line_number}: wrong number of columns")
        utt_id = str(raw["utt_id"]).strip()
        if not utt_id:
            raise ValueError(f"CSV line {line_number}: empty utt_id")
        if utt_id in updates:
            raise ValueError(f"CSV line {line_number}: duplicate utt_id {utt_id!r}")
        if utt_id not in by_id:
            raise ValueError(f"CSV line {line_number}: unknown utt_id {utt_id!r}")
        current = by_id[utt_id]
        if str(raw["text"]) != current.text:
            raise ValueError(
                f"CSV line {line_number}: text for {utt_id!r} does not match the code-switch "
                "set; edit the JSONL directly for text corrections"
            )
        checks: dict[str, str] = {}
        for field in CHECK_FIELDS:
            value = str(raw[field]).strip().lower()
            if value not in ("", YES, NO):
                raise ValueError(
                    f"CSV line {line_number}: {field} must be yes, no or blank; got {raw[field]!r}"
                )
            checks[field] = value
        reviewer = str(raw["reviewer"]).strip()
        if all(checks[field] == YES for field in CHECK_FIELDS):
            if not reviewer:
                raise ValueError(
                    f"CSV line {line_number}: {utt_id!r} is marked all yes but reviewer is missing"
                )
            updates[utt_id] = current.model_copy(
                update={"status": "reviewed", "reviewer": reviewer}
            )
        elif any(checks[field] == NO for field in CHECK_FIELDS):
            updates[utt_id] = current.model_copy(
                update={"status": "needs_review", "reviewer": None}
            )

    new_rows: list[CodeSwitchRow] = []
    changed = 0
    for row in rows:
        replacement = updates.get(row.utt_id, row)
        if replacement != row:
            changed += 1
        new_rows.append(replacement)
    reviewed = sum(1 for row in new_rows if row.status == "reviewed")
    return new_rows, ImportSummary(
        lang=lang,
        reviewed=reviewed,
        remaining=len(new_rows) - reviewed,
        changed=changed,
    )


def import_review_csv(jsonl_path: str | Path, csv_path: str | Path, *, lang: str) -> ImportSummary:
    """Read a set and a review CSV, validate, and rewrite the JSONL canonically."""
    set_path = Path(jsonl_path)
    csv_file = Path(csv_path)
    rows = load_codeswitch_set(set_path)
    csv_text = csv_file.read_text(encoding="utf-8-sig")
    new_rows, summary = apply_review_csv(rows, csv_text, lang=lang)
    content = "".join(
        json.dumps(row.model_dump(mode="json"), ensure_ascii=False) + "\n" for row in new_rows
    )
    set_path.write_text(content, encoding="utf-8")
    return summary
