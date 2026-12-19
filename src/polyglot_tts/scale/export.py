"""Export processed-language manifests and referenced audio as a repo-relative zip."""

from __future__ import annotations

import json
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path

from polyglot_tts.config import LANGUAGES

DEFAULT_DATA_ROOT = Path("data")
FIXED_ZIP_TIME = (1980, 1, 1, 0, 0, 0)


@dataclass(frozen=True)
class ExportSummary:
    """Counts from one `ptl scale export-data` bundle."""

    lang: str
    out: Path
    manifests: int
    audio: int

    def format(self) -> str:
        return (
            f"SCALE EXPORT {self.lang} manifests={self.manifests} audio={self.audio} -> {self.out}"
        )


def _audio_source(raw: str, *, project_root: Path, data_root: Path) -> Path:
    path = Path(raw)
    candidates = (
        [path] if path.is_absolute() else [project_root / path, Path.cwd() / path, data_root / path]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"referenced audio path does not exist: {raw}")


def _zip_member(path: Path, *, project_root: Path, label: str) -> str:
    try:
        return path.resolve().relative_to(project_root).as_posix()
    except ValueError as error:
        raise ValueError(
            f"{label} is outside the data project root {project_root}: {path}"
        ) from error


def export_processed_data(
    lang: str,
    out: str | Path,
    *,
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> ExportSummary:
    """Pack one language's processed manifests, sidecars and referenced audio."""
    if lang not in LANGUAGES:
        raise ValueError(f"unknown language {lang!r}")
    data_root_path = Path(data_root)
    project_root = data_root_path.resolve().parent
    language_dir = data_root_path / "processed" / lang
    if not language_dir.is_dir():
        raise FileNotFoundError(f"no processed manifests directory at {language_dir}")
    manifest_paths = sorted(path for path in language_dir.rglob("*.jsonl") if path.is_file())
    if not manifest_paths:
        raise FileNotFoundError(f"no processed manifests under {language_dir}")

    members: dict[str, Path] = {}
    audio_paths: list[str] = []
    for manifest in manifest_paths:
        members[_zip_member(manifest, project_root=project_root, label="manifest")] = manifest
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            audio = row.get("audio_path") if isinstance(row, dict) else None
            if isinstance(audio, str) and audio.strip():
                audio_paths.append(audio.strip())
    for sidecar in sorted(language_dir.rglob("available_hours.json")):
        if sidecar.is_file():
            members[_zip_member(sidecar, project_root=project_root, label="sidecar")] = sidecar

    audio_members: set[str] = set()
    for raw in audio_paths:
        source = _audio_source(raw, project_root=project_root, data_root=data_root_path)
        member = _zip_member(source, project_root=project_root, label="audio")
        members[member] = source
        audio_members.add(member)

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for member in sorted(members):
            source = members[member]
            info = zipfile.ZipInfo(member, date_time=FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            with source.open("rb") as src, archive.open(info, "w") as dst:
                shutil.copyfileobj(src, dst)
    return ExportSummary(
        lang=lang,
        out=out_path,
        manifests=len(manifest_paths),
        audio=len(audio_members),
    )
