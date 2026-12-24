"""Extend the Chatterbox grapheme tokenizer with the target languages.

Reads the train/val/eval text of every language, adds every NFC grapheme that
the base multilingual tokenizer does not know plus one language token per
target language, and records a warm-start source for each added token. Original
tokens keep their ids and re-running is byte-identical.

The base tokenizer is a character-level BPE with a whitespace pre-tokenizer and
no normaliser of its own; the Python wrapper (`MTLTokenizer`) lowercases and
NFKD-normalises before encoding. This module encodes through the raw tokenizer
and makes both steps explicit, so the extended NFC graphemes are actually used.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from tokenizers import Tokenizer  # type: ignore[import-untyped]

from polyglot_tts.config import LANGUAGES, LanguageConfig

LANGUAGE_TOKEN = "[{}]"
SPACE_TOKEN = "[SPACE]"
ADDED_TOKENS_FILE = "added_tokens.json"
EXTENDED_TOKENIZER_FILE = "mtl_extended.json"
SCHEMA_VERSION = 1

TokenKind = Literal["grapheme", "language"]
WarmstartSource = Literal["unicode_offset", "table", "language_token", "existing", "fallback"]

INDIC_OFFSET_BLOCKS: dict[str, int] = {
    "Gurmukhi": 0x0A00,
    "Tamil": 0x0B80,
    "Bengali": 0x0980,
}
DEVANAGARI_BLOCK = 0x0900
BLOCK_SIZE = 0x80


def normalize_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def collect_graphemes(text: str) -> list[str]:
    """Every non-whitespace lowercased code point of the NFC form, in first-use order."""
    seen: dict[str, None] = {}
    for char in normalize_nfc(text).lower():
        if not char.isspace():
            seen.setdefault(char, None)
    return list(seen)


def unicode_offset_source(char: str, script: str) -> str | None:
    """Map a Gurmukhi/Tamil/Bengali code point to Devanagari at the same offset."""
    block = INDIC_OFFSET_BLOCKS.get(script)
    if block is None:
        return None
    code = ord(char)
    if not block <= code < block + BLOCK_SIZE:
        return None
    return chr(DEVANAGARI_BLOCK + (code - block))


def warmstart_source(
    char: str,
    language: LanguageConfig,
    base_vocab: dict[str, int],
) -> tuple[WarmstartSource, str | None] | None:
    """The source kind and source token for one grapheme, or None for fallback."""
    method = language.warmstart.method
    if method == "unicode_offset":
        candidate = unicode_offset_source(char, language.script)
        if candidate is not None and candidate in base_vocab:
            return "unicode_offset", candidate
        return None
    table = language.warmstart.table or {}
    candidate = table.get(char)
    if candidate is not None and candidate in base_vocab:
        return "table", candidate
    return None


@dataclass(frozen=True)
class AddedToken:
    """One row of `added_tokens.json`."""

    token: str
    id: int
    kind: TokenKind
    language: str
    languages: tuple[str, ...]
    source: WarmstartSource
    source_token: str | None

    def to_json(self) -> dict[str, Any]:
        return {
            "token": self.token,
            "id": self.id,
            "kind": self.kind,
            "language": self.language,
            "languages": list(self.languages),
            "source": self.source,
            "source_token": self.source_token,
        }


@dataclass(frozen=True)
class ExtensionPlan:
    """The complete token-to-id-to-language-to-warm-start table."""

    base_vocab_size: int
    added_tokens: tuple[AddedToken, ...]
    base_repo: str | None = None
    base_revision: str | None = None

    @property
    def extended_vocab_size(self) -> int:
        new = sum(1 for entry in self.added_tokens if entry.source != "existing")
        return self.base_vocab_size + new

    @property
    def new_tokens(self) -> tuple[AddedToken, ...]:
        return tuple(entry for entry in self.added_tokens if entry.source != "existing")

    def to_json(
        self, base_repo: str | None = None, base_revision: str | None = None
    ) -> dict[str, Any]:
        data: dict[str, Any] = {"schema_version": SCHEMA_VERSION}
        resolved_repo = base_repo if base_repo is not None else self.base_repo
        resolved_revision = base_revision if base_revision is not None else self.base_revision
        if resolved_repo is not None:
            data["base_repo"] = resolved_repo
        if resolved_revision is not None:
            data["base_revision"] = resolved_revision
        data["base_vocab_size"] = self.base_vocab_size
        data["extended_vocab_size"] = self.extended_vocab_size
        data["tokens"] = [entry.to_json() for entry in self.added_tokens]
        return data

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> ExtensionPlan:
        entries = tuple(
            AddedToken(
                token=str(entry["token"]),
                id=int(entry["id"]),
                kind=entry["kind"],
                language=str(entry["language"]),
                languages=tuple(entry.get("languages", [entry["language"]])),
                source=entry["source"],
                source_token=entry.get("source_token"),
            )
            for entry in data["tokens"]
        )
        return cls(
            base_vocab_size=int(data["base_vocab_size"]),
            added_tokens=entries,
            base_repo=data.get("base_repo"),
            base_revision=data.get("base_revision"),
        )


def plan_extension(
    base_vocab: dict[str, int],
    texts_by_language: Mapping[str, Iterable[str]],
    language_configs: dict[str, LanguageConfig],
) -> ExtensionPlan:
    """Plan the new graphemes and language tokens deterministically."""
    known_languages = [code for code in LANGUAGES if code in texts_by_language]
    unknown = sorted(set(texts_by_language) - set(LANGUAGES))
    if unknown:
        raise ValueError(f"texts for unknown languages: {unknown}")

    grapheme_languages: dict[str, list[str]] = {}
    for code in known_languages:
        for text in texts_by_language[code]:
            for char in collect_graphemes(text):
                if char in base_vocab:
                    continue
                owners = grapheme_languages.setdefault(char, [])
                if code not in owners:
                    owners.append(code)

    entries: list[AddedToken] = []
    next_id = max(base_vocab.values()) + 1 if base_vocab else 0
    for char in sorted(grapheme_languages, key=ord):
        owners = grapheme_languages[char]
        source: WarmstartSource = "fallback"
        source_token: str | None = None
        for code in owners:
            found = warmstart_source(char, language_configs[code], base_vocab)
            if found is not None:
                source, source_token = found
                break
        entries.append(
            AddedToken(
                token=char,
                id=next_id,
                kind="grapheme",
                language=owners[0],
                languages=tuple(owners),
                source=source,
                source_token=source_token,
            )
        )
        next_id += 1

    for code in LANGUAGES:
        token = LANGUAGE_TOKEN.format(code)
        if token in base_vocab:
            entries.append(
                AddedToken(
                    token=token,
                    id=base_vocab[token],
                    kind="language",
                    language=code,
                    languages=(code,),
                    source="existing",
                    source_token=None,
                )
            )
            continue
        proxy_token = LANGUAGE_TOKEN.format(language_configs[code].proxy_lang)
        source = "language_token" if proxy_token in base_vocab else "fallback"
        entries.append(
            AddedToken(
                token=token,
                id=next_id,
                kind="language",
                language=code,
                languages=(code,),
                source=source,
                source_token=proxy_token if source == "language_token" else None,
            )
        )
        next_id += 1

    return ExtensionPlan(base_vocab_size=len(base_vocab), added_tokens=tuple(entries))


def build_extended_json(base_json: dict[str, Any], plan: ExtensionPlan) -> dict[str, Any]:
    """The base tokenizer JSON plus the appended vocab and added-token entries."""
    data: dict[str, Any] = json.loads(json.dumps(base_json))
    vocab: dict[str, int] = data["model"]["vocab"]
    for entry in plan.new_tokens:
        if entry.token in vocab:
            raise ValueError(f"token {entry.token!r} already exists in the base vocab")
        vocab[entry.token] = entry.id
        data["added_tokens"].append(
            {
                "id": entry.id,
                "content": entry.token,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": False,
            }
        )
    return data


def _dump_json(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2, sort_keys=False) + "\n"


def write_extension(
    base_json_path: str | Path,
    plan: ExtensionPlan,
    out_dir: str | Path,
    base_repo: str | None = None,
    base_revision: str | None = None,
) -> tuple[Path, Path]:
    """Write `mtl_extended.json` and `added_tokens.json`; re-runs are byte-identical."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with Path(base_json_path).open("r", encoding="utf-8") as handle:
        base_json = json.load(handle)
    extended = build_extended_json(base_json, plan)
    extended_path = out / EXTENDED_TOKENIZER_FILE
    added_path = out / ADDED_TOKENS_FILE
    extended_path.write_text(_dump_json(extended), encoding="utf-8")
    added_path.write_text(_dump_json(plan.to_json(base_repo, base_revision)), encoding="utf-8")
    return extended_path, added_path


class ExtendedTokenizer:
    """The raw extended tokenizer plus its id bookkeeping."""

    def __init__(self, tokenizer_path: str | Path) -> None:
        try:
            self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        except Exception as error:  # the library raises nothing more specific
            raise ValueError(f"{tokenizer_path}: not a readable tokenizer file: {error}") from error

    @property
    def vocab(self) -> dict[str, int]:
        return dict(self.tokenizer.get_vocab())

    @property
    def vocab_size(self) -> int:
        return int(self.tokenizer.get_vocab_size())

    def id_for(self, token: str) -> int | None:
        vocab = self.tokenizer.get_vocab()
        token_id = vocab.get(token)
        return None if token_id is None else int(token_id)

    def language_token_id(self, language: str) -> int:
        token_id = self.id_for(LANGUAGE_TOKEN.format(language))
        if token_id is None:
            raise KeyError(f"the extended tokenizer has no {LANGUAGE_TOKEN.format(language)} token")
        return token_id

    def encode(self, text: str, language_id: str | None = None, **kwargs: Any) -> list[int]:
        return encode_text(self.tokenizer, text, language_id, **kwargs)

    def text_to_tokens(
        self, text: str, language_id: str | None = None, **kwargs: Any
    ) -> torch.Tensor:
        return text_to_tokens(self.tokenizer, text, language_id, **kwargs)


_BRACKETED = re.compile(r"\[([^\[\]]+)\]")


def encode_text(
    raw_tokenizer: Tokenizer,
    text: str,
    language_id: str | None = None,
    *,
    lowercase: bool = True,
    nfkd_normalize: bool = False,
) -> list[int]:
    """Preprocess and encode exactly the way `MTLTokenizer` does, with NFC kept.

    `lowercase` and `nfkd_normalize` mirror `MTLTokenizer.preprocess_text`; the
    extended path passes `nfkd_normalize=False` so the added NFC graphemes are
    used. The language token is prepended and whitespace becomes `[SPACE]`.

    One difference: a control token spelled out in the text, such as `[hi]`, is
    encoded with round brackets, so a text can't switch the language.
    """
    prepared = text
    if lowercase:
        prepared = prepared.lower()
    if nfkd_normalize:
        prepared = unicodedata.normalize("NFKD", prepared)
    prepared = _BRACKETED.sub(
        lambda match: (
            match.group(0)
            if raw_tokenizer.token_to_id(match.group(0)) is None
            else f"({match.group(1)})"
        ),
        prepared,
    )
    if language_id:
        prepared = LANGUAGE_TOKEN.format(language_id.lower()) + prepared
    prepared = "".join(SPACE_TOKEN if char.isspace() else char for char in prepared)
    return list(raw_tokenizer.encode(prepared).ids)


def text_to_tokens(
    raw_tokenizer: Tokenizer,
    text: str,
    language_id: str | None = None,
    *,
    lowercase: bool = True,
    nfkd_normalize: bool = False,
) -> torch.Tensor:
    """`encode_text` as a `(1, n)` int64 tensor."""
    ids = encode_text(
        raw_tokenizer, text, language_id, lowercase=lowercase, nfkd_normalize=nfkd_normalize
    )
    return torch.tensor([ids], dtype=torch.int64)


def load_plan(assets_dir: str | Path) -> ExtensionPlan:
    """Read `added_tokens.json` from an extension output directory."""
    path = Path(assets_dir) / ADDED_TOKENS_FILE
    with path.open("r", encoding="utf-8") as handle:
        return ExtensionPlan.from_json(json.load(handle))


def load_extended_tokenizer(assets_dir: str | Path) -> ExtendedTokenizer:
    """Read `mtl_extended.json` from an extension output directory."""
    return ExtendedTokenizer(Path(assets_dir) / EXTENDED_TOKENIZER_FILE)


def tokenizer_sha256(assets_dir: str | Path) -> str:
    """The SHA-256 of the extended tokenizer file."""
    import hashlib

    data = (Path(assets_dir) / EXTENDED_TOKENIZER_FILE).read_bytes()
    return hashlib.sha256(data).hexdigest()
