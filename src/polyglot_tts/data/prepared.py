"""Recognise FLEURS data that is already prepared, so it isn't built again.

Preparing one language downloads up to 1.5 GB and writes over a thousand
clips. Data counts as complete when its manifests are exactly the ones this
version of the code writes and every clip they name is there in full. The
manifests are recognised by a stamp written after a successful build, or by
the checksums below for data that was built before stamps existed.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Literal

from polyglot_tts.config import EvalConfig, LanguageConfig

DataKind = Literal["eval", "full", "train"]

# Raise this when the selection, the text or the audio written by `fleurs.py`
# or `build.py` changes. tests/data/test_prepared.py fails if that is forgotten.
RECIPE_VERSION = 1
STAMP_NAME = "prepared.json"
WAV_HEADER_BYTES = 44
PCM16_BYTES = 2

# Manifest checksums under recipe 1 with the default settings: 100 evaluation
# sentences, seed 1337, 3 hours of training data.
KNOWN_RECIPE_VERSION = 1
KNOWN_EVAL_SETTINGS = {"subset_size": 100, "seed": 1337}
KNOWN_TRAIN_SETTINGS = {"train_hours": 3.0, "nested": False}
KNOWN_MANIFESTS: dict[str, dict[str, str]] = {
    "eval": {
        "pa": "3d90e9fa287ff9051fc9bf19667af49489125023d5bfbdad0d7de666f4da99a0",
        "ta": "feed3230b8c54d7503c4b3266d8309ee1c56e4f46a09964326c8188f44af7f90",
        "bn": "16bbc60419db8ddc95244f533b3dbf4507e83be085795237b10f4c28d81b31cd",
        "ur": "97764d187a40be7cacb705ce5edadf76cb32e888575ccdd19bb6208fa0566f17",
        "fa": "4b4a2a09c898d372900950de1d51b42ca5dac3a6c3e75bb19fc959e470f2d1f2",
        "uk": "6af7fdcaccc21997ab84b806e8bff457836235a2ee5c32e703afb9e91eb5796e",
        "vi": "f9c89d8d3632a12c9f14bfb8246e9f1dbc4943c489d07686fbc4e8b5241fdd00",
        "ro": "c702a2c3f99884495f0102d44edc40e5fbf30cada38964be49518109a3beeb74",
    },
    "train": {
        "pa": "e207c67014cda4619fa5e2f30414d1f4ec1a6ac5297f1195908fdeee360e04c3",
        "ta": "902a68ea1a472ef08cf4776e438962703018c893ca4ef3c0202b81b007ad328c",
        "bn": "9bbc441f517af4fae240aafd1d1772c623446861d1fa9ead0b6eb6349a0d7b6d",
        "ur": "81ed966d3db4f99db9a0fe78b67f1a370a86fbf12ea995092a94e46aa366557c",
        "fa": "ee3a754f622849fb9da9398b6b2e2b6d2c5ae92a9feae75ba4349fa829566e70",
        "vi": "454723f8672fd24db5c984476f1eaa696479c20e0dc04431a1fe53cdd74d3ac4",
        "ro": "7c06b75af8df0560ab36f623b4a01c3e85b2d553e8a87833ee33c8d43a3129a7",
    },
}


def _settings(
    kind: DataKind,
    config: LanguageConfig,
    *,
    eval_config: EvalConfig | None,
    train_hours: float | None,
) -> dict[str, Any]:
    if kind == "eval":
        used = eval_config or EvalConfig()
        return {"subset_size": used.subset_size, "seed": used.seed}
    if kind == "full":
        return {}
    hours = config.train_hours if train_hours is None else train_hours
    return {"train_hours": float(hours), "nested": train_hours is not None}


def _recipe(kind: DataKind, config: LanguageConfig, settings: dict[str, Any]) -> dict[str, Any]:
    from polyglot_tts.data.fleurs import FLEURS_REPO, FLEURS_REVISION

    return {
        "version": RECIPE_VERSION,
        "kind": kind,
        "lang": config.code,
        "fleurs_config": config.fleurs_config,
        "repo": FLEURS_REPO,
        "revision": FLEURS_REVISION,
        **settings,
    }


def _locations(
    kind: DataKind, lang: str, out_dir: Path, train_hours: float | None
) -> tuple[list[Path], Path]:
    """The manifests of one prepared set and the stamp beside them."""
    if kind == "train":
        directory = out_dir / lang
        if train_hours is not None:
            directory = directory / f"h{train_hours:g}"
        return [directory / "train.jsonl", directory / "val.jsonl"], directory / STAMP_NAME
    return [out_dir / f"{lang}.jsonl"], out_dir / f"{lang}.{STAMP_NAME}"


def manifest_digest(paths: list[Path]) -> str:
    """SHA-256 over the names and contents of a set's manifests."""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _rows(paths: list[Path]) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for path in paths
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _missing_audio(rows: list[dict[str, Any]]) -> str | None:
    """The first clip that is absent or shorter than its row says."""
    sizes: dict[Path, dict[str, int]] = {}
    for row in rows:
        path = Path(str(row.get("audio_path") or row.get("gt_audio_path") or ""))
        if path.parent not in sizes:
            # One listing per folder: single look-ups are slow on a mounted drive.
            if path.parent.is_dir():
                with os.scandir(path.parent) as entries:
                    sizes[path.parent] = {e.name: e.stat().st_size for e in entries}
            else:
                sizes[path.parent] = {}
        samples = round(float(row.get("duration_s", 0.0)) * int(row.get("sample_rate", 0)))
        needed = WAV_HEADER_BYTES + max(1, samples) * PCM16_BYTES
        if sizes[path.parent].get(path.name, 0) < needed:
            return path.as_posix()
    return None


def why_incomplete(
    kind: DataKind,
    config: LanguageConfig,
    out_dir: str | Path,
    *,
    eval_config: EvalConfig | None = None,
    train_hours: float | None = None,
) -> str | None:
    """None when the data is complete and current, else what is wrong with it."""
    root = Path(out_dir)
    manifests, stamp = _locations(kind, config.code, root, train_hours)
    for path in manifests:
        if not path.is_file():
            return f"{path} is missing"
    if kind == "train" and not (root / config.code / "available_hours.json").is_file():
        return f"{root / config.code / 'available_hours.json'} is missing"
    settings = _settings(kind, config, eval_config=eval_config, train_hours=train_hours)
    digest = manifest_digest(manifests)
    expected = {"recipe": _recipe(kind, config, settings), "manifests_sha256": digest}
    try:
        stamped = json.loads(stamp.read_text(encoding="utf-8")) == expected
    except (OSError, ValueError):
        stamped = False
    known_settings = {"eval": KNOWN_EVAL_SETTINGS, "train": KNOWN_TRAIN_SETTINGS}.get(kind)
    known = (
        RECIPE_VERSION == KNOWN_RECIPE_VERSION
        and settings == known_settings
        and KNOWN_MANIFESTS.get(kind, {}).get(config.code) == digest
    )
    if not stamped and not known:
        return "its manifests are not the ones this version writes"
    missing = _missing_audio(_rows(manifests))
    return f"{missing} is missing or cut off" if missing is not None else None


def write_stamp(
    kind: DataKind,
    config: LanguageConfig,
    out_dir: str | Path,
    *,
    eval_config: EvalConfig | None = None,
    train_hours: float | None = None,
) -> Path:
    """Record which recipe wrote a set; call it after a successful build."""
    manifests, stamp = _locations(kind, config.code, Path(out_dir), train_hours)
    settings = _settings(kind, config, eval_config=eval_config, train_hours=train_hours)
    payload = {
        "recipe": _recipe(kind, config, settings),
        "manifests_sha256": manifest_digest(manifests),
    }
    temporary = stamp.with_name(f".{stamp.name}.partial")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, stamp)
    return stamp
