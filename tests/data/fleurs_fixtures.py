"""Tiny FLEURS parquet files with the real column layout.

The layout mirrors `google/fleurs` at the pinned revision (inspected on the
real `parquet-data/pa_in/test-00000-of-00001.parquet`): `id`, `num_samples`,
`path`, an `audio` struct with inline `bytes` and a `path` basename, both
transcriptions, and the demographic/language columns.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import cast

import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

from polyglot_tts.types import Audio

AUDIO_STRUCT = pa.struct([("bytes", pa.binary()), ("path", pa.string())])

SCHEMA = pa.schema(
    [
        ("id", pa.int32()),
        ("num_samples", pa.int32()),
        ("path", pa.string()),
        ("audio", AUDIO_STRUCT),
        ("transcription", pa.string()),
        ("raw_transcription", pa.string()),
        ("gender", pa.int64()),
        ("lang_id", pa.int64()),
        ("language", pa.string()),
        ("lang_group_id", pa.int64()),
    ]
)


def wav_bytes(audio: Audio) -> bytes:
    """Encode an Audio as a 16-bit PCM WAV byte string."""
    buffer = io.BytesIO()
    sf.write(buffer, audio.samples, audio.sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def write_fleurs_parquet(path: str | Path, rows: list[dict[str, object]]) -> Path:
    """Write rows shaped like `{"id","stem","audio","text","language"}`.

    `stem` is the clip file stem; the struct `audio.path` holds
    `<stem>.wav` and the top-level `path` a deep extracted path, exactly as in
    the real files.
    """
    path = Path(path)
    columns: dict[str, pa.Array] = {
        "id": pa.array([cast(int, row["id"]) for row in rows], pa.int32()),
        "num_samples": pa.array([len(_audio(row).samples) for row in rows], pa.int32()),
        "path": pa.array(
            [f"/extracted/fleurs/clips/{row['stem']}.wav" for row in rows], pa.string()
        ),
        "audio": pa.array(
            [{"bytes": wav_bytes(_audio(row)), "path": f"{row['stem']}.wav"} for row in rows],
            AUDIO_STRUCT,
        ),
        "transcription": pa.array([str(row["text"]) for row in rows], pa.string()),
        "raw_transcription": pa.array([str(row["text"]) for row in rows], pa.string()),
        "gender": pa.array([1] * len(rows), pa.int64()),
        "lang_id": pa.array([73] * len(rows), pa.int64()),
        "language": pa.array([str(row.get("language", "Punjabi")) for row in rows], pa.string()),
        "lang_group_id": pa.array([4] * len(rows), pa.int64()),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns, schema=SCHEMA), path)
    return path


def _audio(row: dict[str, object]) -> Audio:
    audio = row["audio"]
    if not isinstance(audio, Audio):
        raise TypeError(f"row {row.get('stem')!r}: audio must be an Audio")
    return audio
