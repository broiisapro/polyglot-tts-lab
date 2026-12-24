"""Build the upload plan for the adapters model repository.

Repository layout (shared with the Hub loader):

- ``README.md``: the generated model card.
- ``LICENSE``: this project's MIT notice and the base model's.
- ``<lang>/``: every file under ``artifacts/adapters/<lang>/`` (``meta.json``,
  ``text_rows.safetensors`` and ``lora/adapter_config.json`` plus
  ``lora/adapter_model.safetensors``).
- ``tokenizer/``: every file under ``assets/tokenizer/``
  (``mtl_extended.json`` and ``added_tokens.json``).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from polyglot_tts.config import LANGUAGES

DEFAULT_REPO_NAME = "polyglot-tts-lab-adapters"
CARD_FILENAME = "README.md"
LICENCE_FILENAME = "LICENSE"
TOKENIZER_PREFIX = "tokenizer"
META_FILE = "meta.json"
REQUIRED_ADAPTER_FILES = (
    META_FILE,
    "text_rows.safetensors",
    "lora/adapter_config.json",
    "lora/adapter_model.safetensors",
)
REQUIRED_TOKENIZER_FILES = ("mtl_extended.json", "added_tokens.json")


class PublishError(Exception):
    """A publish request cannot be fulfilled; the message is user-facing."""


@dataclass(frozen=True)
class UploadItem:
    """One local file and its path inside the Hub model repository."""

    source: Path
    repo_path: str


@dataclass(frozen=True)
class UploadPlan:
    """Every file to upload, grouped by language folder plus tokenizer."""

    repo_id: str
    languages: tuple[str, ...]
    items: tuple[UploadItem, ...]

    @property
    def tokenizer_items(self) -> tuple[UploadItem, ...]:
        prefix = f"{TOKENIZER_PREFIX}/"
        return tuple(item for item in self.items if item.repo_path.startswith(prefix))

    def to_json(
        self, *, card_source: str | None = None, licence_source: str | None = None
    ) -> dict[str, object]:
        payload: dict[str, object] = {
            "repo_id": self.repo_id,
            "repo_type": "model",
            "languages": list(self.languages),
            "files": [{"source": str(item.source), "path": item.repo_path} for item in self.items],
        }
        if card_source is not None:
            payload["card"] = {"source": card_source, "path": CARD_FILENAME}
        if licence_source is not None:
            payload["licence"] = {"source": licence_source, "path": LICENCE_FILENAME}
        return payload


def resolve_repo_id(
    repo_id: str | None,
    *,
    account: Callable[[], str | None] | None = None,
    require_real: bool = False,
) -> str:
    """Pick the model repo id: the option, ``HF_USER``, the signed-in ``account`` or a placeholder.

    ``account`` is only called when neither of the first two is given.
    """
    if repo_id is not None and repo_id.strip():
        return repo_id.strip()
    user = os.environ.get("HF_USER", "").strip()
    if not user and account is not None:
        user = account() or ""
    if user:
        return f"{user}/{DEFAULT_REPO_NAME}"
    if require_real:
        raise PublishError("no Hugging Face username: set HF_USER or pass --repo-id")
    return f"<hf-user>/{DEFAULT_REPO_NAME}"


def _visible_files(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file()
        and not any(part.startswith(".") for part in path.relative_to(directory).parts)
    )


def discover_languages(adapters_dir: Path) -> tuple[str, ...]:
    """Trained languages present under ``adapters_dir``, in project order."""
    if not adapters_dir.is_dir():
        return ()
    languages: list[str] = []
    for lang in LANGUAGES:
        directory = adapters_dir / lang
        if not directory.is_dir():
            continue
        missing = [
            relative for relative in REQUIRED_ADAPTER_FILES if not (directory / relative).is_file()
        ]
        if missing:
            raise PublishError(
                f"adapter directory {directory} is missing required loader files: "
                + ", ".join(missing)
            )
        if not _visible_files(directory):
            raise PublishError(f"adapter directory {directory} is empty")
        languages.append(lang)
    return tuple(languages)


def build_plan(*, repo_id: str, adapters_dir: Path, tokenizer_dir: Path) -> UploadPlan:
    """Map adapter folders to ``<lang>/...`` and tokenizer files to ``tokenizer/...``."""
    adapters_dir = Path(adapters_dir)
    tokenizer_dir = Path(tokenizer_dir)
    items: list[UploadItem] = []
    languages = discover_languages(adapters_dir)
    for lang in languages:
        directory = adapters_dir / lang
        for path in _visible_files(directory):
            relative = path.relative_to(directory).as_posix()
            items.append(UploadItem(source=path, repo_path=f"{lang}/{relative}"))
    if tokenizer_dir.is_dir():
        missing_tokenizer = [
            name for name in REQUIRED_TOKENIZER_FILES if not (tokenizer_dir / name).is_file()
        ]
        if missing_tokenizer:
            raise PublishError(
                f"tokenizer directory {tokenizer_dir} is missing required files: "
                + ", ".join(missing_tokenizer)
            )
        for path in _visible_files(tokenizer_dir):
            relative = path.relative_to(tokenizer_dir).as_posix()
            items.append(UploadItem(source=path, repo_path=f"{TOKENIZER_PREFIX}/{relative}"))
    return UploadPlan(repo_id=repo_id, languages=languages, items=tuple(items))
