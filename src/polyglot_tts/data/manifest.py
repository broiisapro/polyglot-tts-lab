"""Shared helpers for writing training manifests (FR-1.2, FR-1.3, FR-1.4).

Text is stored NFC (plus language letter folds such as Romanian
cedilla→comma-below), `text_norm` always comes from `normalize_for_eval`, and
a speaker is only ever a salted SHA-256 of the underlying id.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from polyglot_tts.audio import save_wav
from polyglot_tts.schemas import ManifestRow
from polyglot_tts.text.normalize import normalize_for_eval, normalize_source_text
from polyglot_tts.types import Audio

SPEAKER_SALT_ENV = "PTL_SPEAKER_SALT"
DEFAULT_CV_SPEAKER_SALT = "polyglot-tts-lab/cv/v1"
FLEURS_SPEAKER_SALT = "polyglot-tts-lab/fleurs/v1"


class AnyObject(BaseModel):
    """A JSON object with any fields; they are in `fields`."""

    model_config = ConfigDict(extra="allow")

    @property
    def fields(self) -> dict[str, Any]:
        return self.model_extra or {}


def first_problem(error: ValidationError) -> str:
    """The first thing that is wrong, in one line."""
    first = error.errors(include_url=False)[0]
    field = ".".join(str(part) for part in first["loc"])
    return f"{field}: {first['msg']}" if field else first["msg"]


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"{path} is not a UTF-8 text file") from error


def read_json[Document: BaseModel](path: str | Path, document_type: type[Document]) -> Document:
    """One JSON file; when it is broken, the message names it."""
    path = Path(path)
    try:
        return document_type.model_validate_json(_read_text(path))
    except ValidationError as error:
        raise ValueError(f"{path}: {first_problem(error)}") from error


def read_jsonl[Row: BaseModel](path: str | Path, row_type: type[Row]) -> list[Row]:
    """The rows of a JSONL file; a broken one is named with its file and line."""
    path = Path(path)
    rows: list[Row] = []
    for number, line in enumerate(_read_text(path).split("\n"), start=1):
        if not line.strip():
            continue
        try:
            rows.append(row_type.model_validate_json(line))
        except ValidationError as error:
            raise ValueError(f"{path}, line {number}: {first_problem(error)}") from error
    return rows


def resolve_speaker_salt(environ: Mapping[str, str] | None = None) -> str:
    """The Common Voice speaker salt: `PTL_SPEAKER_SALT` or the default."""
    source = os.environ if environ is None else environ
    salt = source.get(SPEAKER_SALT_ENV, "").strip()
    return salt or DEFAULT_CV_SPEAKER_SALT


def salted_id(salt: str, value: str) -> str:
    """`sha256(salt + value)[:16]`; the raw value never reaches an output."""
    digest = hashlib.sha256(f"{salt}{value}".encode()).hexdigest()
    return digest[:16]


def wav_path(out_dir: str | Path, code: str, utt_id: str) -> Path:
    """`<out_dir>/<code>/wav/<utt_id>.wav`."""
    return Path(out_dir) / code / "wav" / f"{utt_id}.wav"


def write_manifest_rows(rows: Iterable[ManifestRow], path: str | Path) -> None:
    """Write one JSON object per line, keys in `ManifestRow` order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row.model_dump(mode="json"), ensure_ascii=False) + "\n")


def manifest_row(
    *,
    utt_id: str,
    lang: str,
    source: str,
    split: str,
    audio: Audio,
    audio_path: str,
    text: str,
    speaker_id: str,
) -> ManifestRow:
    """Build one validated manifest row with normalized source text and eval norm."""
    normalized_text = normalize_source_text(text, lang)
    return ManifestRow(
        utt_id=utt_id,
        lang=lang,
        source=source,
        split=split,
        audio_path=audio_path,
        sample_rate=audio.sample_rate,
        duration_s=round(audio.duration_s, 6),
        text=normalized_text,
        text_norm=normalize_for_eval(normalized_text, lang),
        speaker_id=speaker_id,
    )


def write_manifest_wav(audio: Audio, path: str | Path) -> None:
    """Save a manifest clip as 16-bit PCM WAV, creating the directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_wav(audio, path)
