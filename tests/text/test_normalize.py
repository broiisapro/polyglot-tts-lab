"""Tests for the shared evaluation normaliser."""

import unicodedata

import jiwer

from polyglot_tts.text.normalize import normalize_for_eval


def test_nfc_nfd_vietnamese_cer_zero() -> None:
    precomposed = "Tiếng Việt có dấu"
    decomposed = unicodedata.normalize("NFD", precomposed)
    assert precomposed != decomposed

    reference = normalize_for_eval(precomposed, "vi")
    hypothesis = normalize_for_eval(decomposed, "vi")
    assert reference == hypothesis
    assert jiwer.cer(reference, hypothesis) == 0.0


def test_zwnj_is_kept_in_persian() -> None:
    text = "می\u200cروم"
    assert normalize_for_eval(text, "fa") == text


def test_arabic_form_mapping_applies_to_fa_and_ur_only() -> None:
    arabic = "يك كتاب"
    mapped = "یک کتاب"
    assert normalize_for_eval(arabic, "fa") == mapped
    assert normalize_for_eval(arabic, "ur") == mapped
    assert normalize_for_eval(arabic, "vi") == arabic


def test_apostrophe_kept_intra_word_and_stripped_at_edges() -> None:
    assert normalize_for_eval("don't", "ro") == "don't"
    assert normalize_for_eval("l’histoire", "ro") == "l'histoire"
    assert normalize_for_eval("'hello'", "ro") == "hello"
    assert normalize_for_eval("’quote’", "ro") == "quote"


def test_gurmukhi_tamil_bengali_combining_marks_untouched() -> None:
    assert normalize_for_eval("ਸਤ ਸ੍ਰੀ ਅਕਾਲ", "pa") == "ਸਤ ਸ੍ਰੀ ਅਕਾਲ"
    assert normalize_for_eval("தமிழ் நாடு", "ta") == "தமிழ் நாடு"
    assert normalize_for_eval("বাংলা ভাষা", "bn") == "বাংলা ভাষা"


def test_bengali_hasanta_is_not_mistaken_for_punctuation() -> None:
    word = "সংস্কৃত"
    assert normalize_for_eval(word, "bn") == word


def test_punctuation_and_symbols_stripped_and_whitespace_collapsed() -> None:
    assert normalize_for_eval("Hello,   world!  ★", "ro") == "hello world"


def test_case_is_lowered_for_cased_scripts() -> None:
    assert normalize_for_eval("КИЇВ", "uk") == "київ"
    assert normalize_for_eval("București", "ro") == "bucurești"


def test_digits_survive_and_inner_hyphen_is_removed() -> None:
    assert normalize_for_eval("COVID-19", "ro") == "covid19"
