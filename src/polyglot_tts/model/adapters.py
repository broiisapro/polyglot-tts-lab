"""Resolve local and Hugging Face Hub adapter sources.

Hugging Face sources use one of these forms (``@<revision>`` is optional and
pins ``revision`` passed to ``snapshot_download``)::

    hf://<user>/<repo>/<lang>
    hf://<user>/<repo>/<lang>@<revision>
    hf://<user>/<repo>@<revision>/<lang>

The adapter repository layout matches ``ptl publish-adapters``:

- ``README.md`` at the repo root (model card).
- ``<lang>/`` mirrors ``artifacts/adapters/<lang>/``: ``meta.json``,
  ``text_rows.safetensors``, ``lora/adapter_config.json`` and
  ``lora/adapter_model.safetensors``.
- ``tokenizer/`` mirrors ``assets/tokenizer/``: ``mtl_extended.json`` and
  ``added_tokens.json``.

Only the requested language folder and ``tokenizer/`` are downloaded with
``huggingface_hub.snapshot_download`` (``allow_patterns=[\"<lang>/**\",
\"tokenizer/**\"]``); the snapshot is cached in the standard Hugging Face cache
so it loads exactly like a local adapter root. Local sources are directories
containing ``<lang>/...`` (or the language directory itself) and are wrapped
the same way.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from polyglot_tts.config import LANGUAGES

HF_PREFIX = "hf://"
TOKENIZER_PREFIX = "tokenizer"
TOKENIZER_FILES = ("mtl_extended.json", "added_tokens.json")
LORA_SUBDIR = "lora"


@dataclass(frozen=True)
class HfAdapterSpec:
    """Parsed ``hf://`` adapter source."""

    repo_id: str
    language: str
    revision: str | None = None


@dataclass(frozen=True)
class AdapterLocation:
    """Resolved adapter root and tokenizer location."""

    source: str
    root: Path
    language_dir: Path | None
    tokenizer_dir: Path | None
    spec: HfAdapterSpec | None = None
    revision: str | None = None


def parse_hf_adapter(source: str) -> HfAdapterSpec | None:
    """Parse an ``hf://`` adapter source; return None for local paths."""
    if not source.startswith(HF_PREFIX):
        return None
    rest = source[len(HF_PREFIX) :].strip("/")
    if not rest:
        raise ValueError(
            "empty Hugging Face adapter source; expected hf://<user>/<repo>/<lang>[@<revision>]"
        )
    parts = rest.split("/")
    revision: str | None = None
    if "@" in parts[-1]:
        language_part, revision = parts[-1].split("@", 1)
        if not language_part or not revision:
            raise ValueError(f"invalid Hugging Face adapter source {source!r}")
        parts[-1] = language_part
    elif len(parts) >= 2 and "@" in parts[1]:
        parts[1], revision = parts[1].split("@", 1)
        if not revision:
            raise ValueError(f"invalid Hugging Face adapter source {source!r}")
    if len(parts) != 3 or any(not part for part in parts):
        raise ValueError(
            f"invalid Hugging Face adapter source {source!r}; "
            "expected hf://<user>/<repo>/<lang>[@<revision>]"
        )
    user, repo, language = parts
    if language not in LANGUAGES:
        raise ValueError(
            f"unsupported language {language!r} in {source!r}; choose from {', '.join(LANGUAGES)}"
        )
    return HfAdapterSpec(repo_id=f"{user}/{repo}", language=language, revision=revision)


def adapter_allow_patterns(language: str) -> list[str]:
    """File patterns downloaded for one language plus the tokenizer."""
    return [f"{language}/**", f"{TOKENIZER_PREFIX}/**"]


def _tokenizer_from(root: Path, fallback: str | Path | None) -> Path | None:
    candidate = root / TOKENIZER_PREFIX
    if all((candidate / name).is_file() for name in TOKENIZER_FILES):
        return candidate
    if fallback is not None:
        return Path(fallback)
    return None


def _required_adapter_files(language_dir: Path) -> list[Path]:
    return [
        language_dir / LORA_SUBDIR / "adapter_config.json",
        language_dir / LORA_SUBDIR / "adapter_model.safetensors",
        language_dir / "text_rows.safetensors",
    ]


def _resolve_hf(
    spec: HfAdapterSpec,
    *,
    source: str,
    language: str | None,
    fallback_tokenizer_dir: str | Path | None,
) -> AdapterLocation:
    if language is not None and language != spec.language:
        raise ValueError(
            f"adapter source {source!r} is for language {spec.language!r}, not {language!r}"
        )
    import huggingface_hub

    kwargs: dict[str, Any] = {"allow_patterns": adapter_allow_patterns(spec.language)}
    if spec.revision is not None:
        kwargs["revision"] = spec.revision
    snapshot_value = huggingface_hub.snapshot_download(repo_id=spec.repo_id, **kwargs)
    snapshot = Path(str(snapshot_value))
    if not snapshot.is_dir():
        raise FileNotFoundError(f"adapter snapshot for {source!r} is missing: {snapshot}")
    language_dir = snapshot / spec.language
    if not all(path.is_file() for path in _required_adapter_files(language_dir)):
        raise FileNotFoundError(
            f"adapter snapshot {snapshot} is missing language {spec.language!r} "
            f"(expected {spec.language}/lora/adapter_config.json and "
            f"{spec.language}/text_rows.safetensors)"
        )
    return AdapterLocation(
        source=source,
        root=snapshot,
        language_dir=language_dir,
        tokenizer_dir=_tokenizer_from(snapshot, fallback_tokenizer_dir),
        spec=spec,
        revision=spec.revision,
    )


def _resolve_local(
    source: str,
    *,
    language: str | None,
    fallback_tokenizer_dir: str | Path | None,
) -> AdapterLocation:
    path = Path(source).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"adapter path does not exist: {path}")
    if not path.is_dir():
        raise ValueError(f"adapter path must be a directory: {path}")
    root = path
    language_dir: Path | None = None
    if language is not None:
        if (path / language).is_dir():
            root = path
            language_dir = path / language
        elif path.name == language and (path / LORA_SUBDIR).is_dir():
            root = path.parent
            language_dir = path
        elif (path / LORA_SUBDIR).is_dir() and (path / "text_rows.safetensors").is_file():
            root = path.parent
            language_dir = path
            if path.name != language and not path.name.startswith(f"{language}-"):
                raise FileNotFoundError(f"adapter path {path} is missing language {language!r}")
        else:
            raise FileNotFoundError(
                f"adapter path {path} is missing language {language!r} (expected {path / language})"
            )
        if not all(item.is_file() for item in _required_adapter_files(language_dir)):
            raise FileNotFoundError(
                f"adapter path {language_dir} is missing adapter files for language {language!r}"
            )
    return AdapterLocation(
        source=source,
        root=root,
        language_dir=language_dir,
        tokenizer_dir=_tokenizer_from(root, fallback_tokenizer_dir),
    )


def resolve_adapter_source(
    source: str | Path,
    *,
    language: str | None = None,
    tokenizer_dir: str | Path | None = None,
) -> AdapterLocation:
    """Resolve a local path or ``hf://`` source into an adapter location.

    ``language`` selects the adapter subdirectory for local roots and must match
    the language encoded in an ``hf://`` source. ``tokenizer_dir`` is used when
    a local root has no ``tokenizer/`` folder; Hub snapshots use their
    ``tokenizer/`` folder when present.
    """
    source_text = str(source)
    if source_text.startswith(HF_PREFIX):
        spec = parse_hf_adapter(source_text)
        assert spec is not None
        return _resolve_hf(
            spec,
            source=source_text,
            language=language,
            fallback_tokenizer_dir=tokenizer_dir,
        )
    return _resolve_local(source_text, language=language, fallback_tokenizer_dir=tokenizer_dir)
