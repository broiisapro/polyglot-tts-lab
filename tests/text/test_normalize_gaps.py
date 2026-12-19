"""Normaliser folds format chars, Arabic diacritics, digits and apostrophes."""

from __future__ import annotations

import unicodedata

from polyglot_tts.eval.metrics import cer
from polyglot_tts.text.normalize import normalize_for_eval


def test_format_characters_are_dropped_except_zwnj() -> None:
    assert normalize_for_eval("a\u200bb\u200dc\u200ed\ufeffe\u00adf", "fa") == "abcdef"
    assert normalize_for_eval("a\u2060b\u202ac", "pa") == "abc"
    assert normalize_for_eval("می\u200cروم", "fa") == "می\u200cروم"
    assert normalize_for_eval("a\u200cb", "ro") == "a\u200cb"


def test_arabic_diacritics_are_dropped_for_fa_and_ur_only() -> None:
    vocalized = "\u0645\u064f\u062d\u064e\u0645\u0651\u064e\u062f\u0670"
    plain = "\u0645\u062d\u0645\u062f"
    assert normalize_for_eval(vocalized, "fa") == plain
    assert normalize_for_eval(vocalized, "ur") == plain
    assert normalize_for_eval(vocalized, "en") == unicodedata.normalize("NFC", vocalized)
    for codepoint in range(0x064B, 0x0653):
        assert normalize_for_eval(f"\u0645{chr(codepoint)}\u062d", "fa") == "\u0645\u062d"


def test_unicode_decimal_digits_map_to_ascii() -> None:
    assert normalize_for_eval("١٢٣", "fa") == "123"
    assert normalize_for_eval("੧੨੩", "pa") == "123"
    assert normalize_for_eval("१२३", "hi") == "123"
    assert normalize_for_eval("１２３", "vi") == "123"
    assert normalize_for_eval("۲۰۲۶", "fa") == "2026"


def test_curly_apostrophes_fold_to_ascii() -> None:
    assert normalize_for_eval("l’histoire", "ro") == "l'histoire"
    assert normalize_for_eval("l‘histoire", "ro") == "l'histoire"
    assert normalize_for_eval("lʼhistoire", "ro") == "l'histoire"
    assert normalize_for_eval("’quote’", "ro") == "quote"


def test_cer_zero_for_pairs_differing_only_by_folded_forms() -> None:
    assert cer("abc", "a\u200bb\u2060c", lang="fa") == 0.0
    assert cer("2026", "٢٠٢٦", lang="fa") == 0.0
    assert cer("2026", "੨੦੨੬", lang="pa") == 0.0
    assert cer("l'histoire", "l’histoire", lang="ro") == 0.0
    assert cer("محمد", "\u0645\u064f\u062d\u064e\u0645\u0651\u064e\u062f\u0670", lang="ur") == 0.0
