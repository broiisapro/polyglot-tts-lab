"""The single text normaliser shared by every evaluation path.

The order of operations is fixed by the project specification:
NFC, lowercase, punctuation and symbol removal (keeping intra-word
apostrophes and the zero-width non-joiner), whitespace collapse.
Persian and Urdu additionally map the Arabic-form yeh and kaf to their
Perso-Arabic counterparts and drop Arabic diacritics. Romanian cedilla letters
(ş, ţ, Ş, Ţ) map to the comma-below forms (ș, ț, Ș, Ț) for stored data and eval
text. Unicode format characters are dropped except ZWNJ, every Unicode decimal
digit maps to ASCII, and curly apostrophes fold to ASCII.
"""

import unicodedata

APOSTROPHES = frozenset({"'", "\u2019"})
APOSTROPHE_FOLDS = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'"})
ZWNJ = "\u200c"
ARABIC_FORM_MAP: dict[str, str | int | None] = {"\u064a": "\u06cc", "\u0643": "\u06a9"}
MAPPED_LANGUAGES = frozenset({"fa", "ur"})
ARABIC_DIACRITIC_RANGE = (0x064B, 0x0652)
ARABIC_SUPERSCRIPT_ALEF = "\u0670"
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


def _is_arabic_diacritic(char: str, lang: str) -> bool:
    if lang not in MAPPED_LANGUAGES:
        return False
    return (
        ARABIC_DIACRITIC_RANGE[0] <= ord(char) <= ARABIC_DIACRITIC_RANGE[1]
        or char == ARABIC_SUPERSCRIPT_ALEF
    )


def _map_decimal_digits(text: str) -> str:
    mapped: list[str] = []
    for char in text:
        if unicodedata.category(char) == "Nd":
            mapped.append(str(unicodedata.decimal(char)))
        else:
            mapped.append(char)
    return "".join(mapped)


def _strip_punctuation_and_symbols(text: str, lang: str) -> str:
    kept: list[str] = []
    for index, char in enumerate(text):
        category = unicodedata.category(char)
        if _is_arabic_diacritic(char, lang):
            continue
        if category == "Cf":
            if char == ZWNJ:
                kept.append(char)
            continue
        if category[0] not in {"P", "S"}:
            kept.append(char)
        elif char in APOSTROPHES and _is_intra_word_apostrophe(text, index):
            kept.append(char)
    return "".join(kept)


def has_words(text: str) -> bool:
    """Whether a text has a letter or digit, so that there is something to speak."""
    return any(char.isalnum() for char in text)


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
    normalized = normalized.translate(APOSTROPHE_FOLDS)
    normalized = _map_decimal_digits(normalized)
    normalized = _strip_punctuation_and_symbols(normalized, lang)
    return " ".join(normalized.split())
