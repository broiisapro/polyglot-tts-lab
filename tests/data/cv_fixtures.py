"""Synthetic Common Voice v27 archives.

The layout and TSV columns mirror the documented v27.0 archive: a locale
directory with `clips/*.mp3`, `clip_durations.tsv` (`clip`, `duration[ms]`),
`validated.tsv` and the split TSVs with `client_id`, `path`, `sentence_id`,
`sentence`, `sentence_domain`, `up_votes`, `down_votes`, `age`, `gender`,
`accents`, `variant`, `locale`, `segment`. All audio is generated locally.
The TSVs are written unquoted, like the real archives: Common Voice does not
CSV-quote fields, so a `"` inside a sentence is literal text.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from polyglot_tts.audio import save_mp3
from polyglot_tts.types import Audio
from tests.fixtures.synth import sine

CV_COLUMNS = (
    "client_id",
    "path",
    "sentence_id",
    "sentence",
    "sentence_domain",
    "up_votes",
    "down_votes",
    "age",
    "gender",
    "accents",
    "variant",
    "locale",
    "segment",
)


def cv_row(
    index: int,
    *,
    speaker: str,
    duration_s: float = 3.0,
    text: str | None = None,
    up_votes: int = 2,
    down_votes: int = 0,
    frequency_hz: float | None = None,
) -> dict[str, Any]:
    """One synthetic archive row (no clip path; the writer adds it)."""
    return {
        "client_id": speaker,
        "sentence": text if text is not None else "це тестове речення для перевірки якості",
        "up_votes": up_votes,
        "down_votes": down_votes,
        "audio": sine(
            frequency_hz if frequency_hz is not None else 300.0 + 17.0 * index, duration_s
        ),
    }


def write_cv_archive(
    root: str | Path,
    rows: list[dict[str, Any]],
    *,
    tsv_name: str = "validated.tsv",
    locale: str = "uk",
    with_durations: bool = True,
    clips_dir: bool = True,
) -> Path:
    """Write an extracted-archive directory and return its root."""
    root = Path(root)
    clips = root / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    tsv_paths = root / tsv_name
    records: list[dict[str, str]] = []
    for index, row in enumerate(rows):
        clip_name = str(row.get("path") or f"common_voice_{locale}_{100000 + index}.mp3")
        audio = row["audio"]
        if not isinstance(audio, Audio):
            raise TypeError("row audio must be an Audio")
        if clips_dir:
            save_mp3(audio, clips / clip_name, kbps=64)
        record = {column: "" for column in CV_COLUMNS}
        record.update(
            {
                "client_id": str(row["client_id"]),
                "path": clip_name,
                "sentence_id": str(index),
                "sentence": str(row["sentence"]),
                "sentence_domain": "",
                "up_votes": str(row["up_votes"]),
                "down_votes": str(row["down_votes"]),
                "age": "",
                "gender": "",
                "accents": "",
                "variant": "",
                "locale": locale,
                "segment": "",
            }
        )
        records.append(record)
    with tsv_paths.open("w", encoding="utf-8", newline="") as handle:
        handle.write("\t".join(CV_COLUMNS) + "\n")
        for record in records:
            values = [record[column] for column in CV_COLUMNS]
            if any("\t" in value or "\n" in value for value in values):
                raise ValueError("Common Voice TSV fields cannot contain tabs or newlines")
            handle.write("\t".join(values) + "\n")
    if with_durations:
        with (root / "clip_durations.tsv").open("w", encoding="utf-8", newline="") as handle:
            handle.write("clip\tduration[ms]\n")
            for record, row in zip(records, rows, strict=True):
                audio = row["audio"]
                if not isinstance(audio, Audio):
                    raise TypeError("row audio must be an Audio")
                handle.write(f"{record['path']}\t{round(audio.duration_s * 1000)}\n")
    return root
