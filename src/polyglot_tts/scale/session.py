"""Parallel-session safety: shared tokenizer write-once and per-language locks."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from polyglot_tts.config import LANGUAGES

DEFAULT_LOCK_TIMEOUT_S = 120.0
TOKENIZER_LOCK_STALE_S = 900.0
LANGUAGE_LOCK_STALE_S = 24 * 3600.0


class LanguageLockError(RuntimeError):
    """Raised when another Colab session already holds a language lock."""


def sha256_directory(directory: str | Path) -> str:
    """SHA-256 over every sorted relative file name and byte in a directory."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"not a directory: {root}")
    digest = hashlib.sha256()
    for file in sorted(candidate for candidate in root.rglob("*") if candidate.is_file()):
        digest.update(file.relative_to(root).as_posix().encode("utf-8"))
        digest.update(file.read_bytes())
    return digest.hexdigest()


@contextmanager
def _exclusive_lock_file(
    lock_path: Path, *, timeout_s: float = DEFAULT_LOCK_TIMEOUT_S, stale_after_s: float
) -> Iterator[None]:
    """Create a lock file with O_EXCL, waiting briefly for concurrent holders."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            try:
                age = time.time() - lock_path.stat().st_mtime
            except FileNotFoundError:
                continue
            if age > stale_after_s:
                lock_path.unlink(missing_ok=True)
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError(f"timed out waiting for lock {lock_path}") from None
            time.sleep(0.05)
            continue
        try:
            os.write(fd, json.dumps({"pid": os.getpid(), "created_at": time.time()}).encode())
        finally:
            os.close(fd)
        break
    try:
        yield
    finally:
        lock_path.unlink(missing_ok=True)


def prepare_shared_tokenizer(
    target: str | Path,
    expected_sha256: str,
    *,
    source: str | Path | None = None,
) -> str:
    """Verify a shared tokenizer directory, writing it once from `source` if absent.

    Existing directories are only verified and never overwritten. A new directory
    is copied into a temporary sibling, hashed, and atomically renamed into place
    under an exclusive lock so parallel sessions cannot race different tokenizers.
    """
    expected = expected_sha256.strip().lower()
    if len(expected) != 64 or any(char not in "0123456789abcdef" for char in expected):
        raise ValueError(
            f"expected sha256 must be 64 lowercase hex characters, got {expected_sha256!r}"
        )
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.parent / f".{path.name}.lock"
    with _exclusive_lock_file(lock_path, stale_after_s=TOKENIZER_LOCK_STALE_S):
        if path.exists():
            actual = sha256_directory(path)
            if actual != expected:
                raise ValueError(
                    f"shared tokenizer sha256 mismatch at {path}: expected {expected}, got {actual}"
                )
            return actual
        if source is None:
            raise FileNotFoundError(
                f"shared tokenizer is missing at {path}; provide its directory or upload it once"
            )
        source_path = Path(source)
        if not source_path.is_dir():
            raise FileNotFoundError(f"tokenizer source directory not found: {source_path}")
        temporary = Path(tempfile.mkdtemp(prefix=f".{path.name}.tmp-", dir=str(path.parent)))
        try:
            shutil.copytree(source_path, temporary, dirs_exist_ok=True)
            actual = sha256_directory(temporary)
            if actual != expected:
                raise ValueError(
                    f"source tokenizer sha256 mismatch: expected {expected}, got {actual}"
                )
            try:
                os.rename(temporary, path)
            except OSError:
                if path.exists():
                    shutil.rmtree(temporary, ignore_errors=True)
                    existing = sha256_directory(path)
                    if existing != expected:
                        raise ValueError(
                            f"shared tokenizer sha256 mismatch at {path}: "
                            f"expected {expected}, got {existing}"
                        ) from None
                    return existing
                raise
        except BaseException:
            if temporary.exists():
                shutil.rmtree(temporary, ignore_errors=True)
            raise
    return expected


@contextmanager
def language_lock(
    lock_dir: str | Path,
    lang: str,
    session_id: str,
    *,
    stale_after_s: float = LANGUAGE_LOCK_STALE_S,
) -> Iterator[Path]:
    """Hold a per-language lock file until the surrounding run finishes.

    A different session holding a fresh lock raises `LanguageLockError`; the same
    session id may take over its own lock after a disconnected attempt, and stale
    locks older than the threshold can be reclaimed.
    """
    if lang not in LANGUAGES:
        raise ValueError(f"unknown language {lang!r}")
    if not session_id.strip():
        raise ValueError("session_id must be non-empty")
    root = Path(lock_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{lang}.lock"
    payload = {
        "lang": lang,
        "session_id": session_id,
        "pid": os.getpid(),
        "acquired_at": time.time(),
    }
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            owner = None
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(existing, dict):
                    owner = existing.get("session_id")
            except (OSError, ValueError):
                existing = None
            try:
                age = time.time() - path.stat().st_mtime
            except FileNotFoundError:
                continue
            if owner == session_id:
                path.unlink(missing_ok=True)
                continue
            if age > stale_after_s:
                path.unlink(missing_ok=True)
                continue
            raise LanguageLockError(
                f"language {lang!r} is already locked by session {owner!r} ({age:.0f}s old); "
                "refusing to start a parallel run for the same language"
            ) from None
        try:
            os.write(fd, json.dumps(payload).encode("utf-8"))
        finally:
            os.close(fd)
        break
    try:
        yield path
    finally:
        try:
            current = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(current, dict) and current.get("session_id") == session_id:
                path.unlink(missing_ok=True)
        except (OSError, ValueError):
            path.unlink(missing_ok=True)
