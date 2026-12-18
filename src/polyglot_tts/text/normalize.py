"""The single text normaliser shared by every evaluation path.

The order of operations is fixed by the project specification:
NFC, lowercase, punctuation and symbol removal (keeping intra-word
apostrophes and the zero-width non-joiner), whitespace collapse.
Persian and Urdu additionally map the Arabic-form yeh and kaf to their
Perso-Arabic counterparts. Romanian cedilla letters (ş, ţ, Ş, Ţ) are mapped to
the comma-below forms (ș, ț, Ș, Ț) used by FLEURS for both stored data and eval
text.
"""

import unicodedata

APOSTROPHES = frozenset({"'", "\u2019"})
ARABIC_FORM_MAP: dict[str, str | int | None] = {"\u064a": "\u06cc", "\u0643": "\u06a9"}
MAPPED_LANGUAGES = frozenset({"fa", "ur"})
ROMANIAN_CEDILLA_MAP = str.maketrans(
    {
        "\u015f": "\u0219",  # ş -> ș
        "\u0163": "\u021b",  # ţ -> ț
        "\u015e": "\u0218",  # Ş -> Ș
        "\u0162": "\u021a",  # Ţ -> Ț
    }
)


def _is_intra_word_apostrophe(text: str, index: int) -> bool:
    if not 0 < index < len(text) - 1:
        return False
    return text[index - 1].isalnum() and text[index + 1].isalnum()


def _strip_punctuation_and_symbols(text: str) -> str:
    kept: list[str] = []
    for index, char in enumerate(text):
        category = unicodedata.category(char)
        if category[0] not in {"P", "S"}:
            kept.append(char)
        elif char in APOSTROPHES and _is_intra_word_apostrophe(text, index):
            kept.append(char)
    return "".join(kept)


def normalize_source_text(text: str, lang: str) -> str:
    """NFC source text with language-specific letter folds for stored data."""
    normalized = unicodedata.normalize("NFC", text)
    if lang == "ro":
        normalized = normalized.translate(ROMANIAN_CEDILLA_MAP)
    return normalized


def normalize_for_eval(text: str, lang: str) -> str:
    """Normalise reference and hypothesis text before CER/WER scoring."""
    normalized = normalize_source_text(text, lang).lower()
    if lang in MAPPED_LANGUAGES:
        normalized = normalized.translate(str.maketrans(ARABIC_FORM_MAP))
    normalized = _strip_punctuation_and_symbols(normalized)
    return " ".join(normalized.split())
