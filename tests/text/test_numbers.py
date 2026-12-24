"""Numbers are spelled out in every language, and nothing else changes.

`spelled_numbers.json` holds the expected words for plain numbers. They come from
ICU 79.1 (CLDR 49), which runs the same published rules with its own engine.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from polyglot_tts.config import LANGUAGES
from polyglot_tts.text.numbers import spell_out_numbers
from polyglot_tts.text.spellout import load_rules

TABLE: dict[str, dict[str, str]] = json.loads(
    (Path(__file__).parent / "spelled_numbers.json").read_text(encoding="utf-8")
)
DECIMAL_COMMA = {"uk", "vi", "ro"}


def _plain(text: str) -> str:
    return text.replace("\u02bc", "'")


@pytest.mark.parametrize("lang", LANGUAGES)
def test_plain_numbers_match_the_reference_table(lang: str) -> None:
    assert len(TABLE[lang]) >= 40
    for number, words in TABLE[lang].items():
        written = number.replace(".", ",") if lang in DECIMAL_COMMA else number
        assert spell_out_numbers(written, lang) == _plain(words), number


@pytest.mark.parametrize("lang", LANGUAGES)
def test_every_rule_refers_to_rules_that_exist(lang: str) -> None:
    rules = load_rules(lang)
    text = (Path("src/polyglot_tts/text/cldr") / f"{lang}.txt").read_text(encoding="utf-8")
    for name in re.findall(r"[<>=](%[a-z%-]+)[<>=]", text):
        assert name in rules.sets


@pytest.mark.parametrize("lang", LANGUAGES)
def test_text_without_digits_is_returned_unchanged(lang: str) -> None:
    for text in (
        "",
        "  a - b,  c: d/e %  ",
        "e\u0301 \u00e9 \u09df \u02bc \u2019 ½",
        "x\u200cy\u00a0z\n",
    ):
        assert spell_out_numbers(text, lang) is text


@pytest.mark.parametrize("lang", LANGUAGES)
def test_the_text_around_a_number_is_kept(lang: str) -> None:
    seven = _plain(TABLE[lang]["7"])
    assert (
        spell_out_numbers("  (~7),  e\u0301\u00a0«x»\n", lang)
        == f"  (~{seven}),  e\u0301\u00a0«x»\n"
    )


@pytest.mark.parametrize("lang", LANGUAGES)
@pytest.mark.parametrize("zero", [0x0660, 0x06F0, 0x0966, 0x09E6, 0x0A66, 0x0BE6, 0xFF10])
def test_digits_of_other_scripts_say_the_same(lang: str, zero: int) -> None:
    for number in ("7", "1967", "10:35"):
        native = "".join(chr(zero + int(c)) if c.isdigit() else c for c in number)
        assert spell_out_numbers(native, lang) == spell_out_numbers(number, lang)


@pytest.mark.parametrize("lang", LANGUAGES)
def test_forms_that_every_language_reads_alike(lang: str) -> None:
    say = {number: _plain(words) for number, words in TABLE[lang].items()}

    def spell(text: str) -> str:
        return spell_out_numbers(text, lang)

    # Thousands separators: the language's own, no-break spaces, and three zeros.
    own = "." if lang in DECIMAL_COMMA else ","
    assert spell(f"1{own}234{own}567") == say["1234567"]
    assert spell("1\u00a0234\u202f567") == say["1234567"]
    assert spell("40,000") == spell("40.000") == say["40000"]
    # Times, scores, ranges and codes: the numbers one after the other.
    assert spell("10:00") == say["10"]
    assert spell("10:00-11:00") == f"{say['10']} - {say['11']}"
    assert spell("3:2") == f"{say['3']} {say['2']}"
    assert spell("9:42") == f"{say['9']} {say['42']}"
    assert spell("10:05") == f"{say['10']} {say['0']} {say['5']}"
    assert spell("6-6") == f"{say['6']} - {say['6']}"
    assert spell("1–3") == f"{say['1']} - {say['3']}"
    assert spell("7/11") == f"{say['7']} {say['11']}"
    assert spell("1.2.3") == f"{say['1']} {say['2']} {say['3']}"
    assert spell("007") == f"{say['0']} {say['0']} {say['7']}"
    assert spell("1" * 20) == " ".join([say["1"]] * 20)
    # Fractions, signs and letters.
    assert spell("2½") == spell("2.5")
    assert spell("−7") == spell("-7") == say["-7"]
    assert spell("M7") == f"M {say['7']}"
    assert spell("7mm") == f"{say['7']} mm"
    # The full stop after a number ends the sentence.
    assert spell("7.") == f"{say['7']}."
    assert not any(c.isdigit() for c in spell("1,2,3 4.5.6 7:8:9 0,0 99999999999999999999 1/2/3"))


CASES = {
    "uk": {
        "5%-7%": "п'ять відсотків - сім відсотків",
        "50%5": "п'ятдесят відсотків п'ять",
        "5-А клас": "п'ять-А клас",
        "з 5—а потім": "з п'ять—а потім",
        "1-ша, 2-га, 3-тя": "перша, друга, третя",
        "7-ма, 8-ма": "сьома, восьма",
        "3-є": "третє",
        "3-третя": "три-третя",
        "3-тій": "третій",
        "2-ю": "другою",
        "5-ту": "п'яту",
        "5-у": "п'яту",
        "у 7-му класі": "у сьомому класі",
        "7-ми": "семи",
        "90-ми роками": "дев'яностими роками",
        "1990-ті": "тисяча дев'ятсот дев'яності",
        "40-а": "сорокова",
        "100-річчя": "сторіччя",
        "28.07.988": "двадцять вісім нуль сім дев'ятсот вісімдесят вісім",
        "1.234.567": "один мільйон двісті тридцять чотири тисячі п'ятсот шістдесят сім",
        "у 1966 році": "у тисяча дев'ятсот шістдесят шостому році",
        "15 серпня 1940 року": "п'ятнадцять серпня тисяча дев'ятсот сорокового року",
        "2009 рік": "дві тисячі дев'ятий рік",
        "1000 років": "одна тисяча років",
        "30 000 людей": "тридцять тисяч людей",
        "у 2011 300 осіб": "у дві тисячі одинадцять триста осіб",
        "2.4 ГГц": "дві цілих чотири десятих ГГц",
        "5,0": "п'ять цілих нуль десятих",
        "1%": "один відсоток",
        "22 %": "двадцять два відсотки",
        "12%": "дванадцять відсотків",
        "2,5%": "дві цілих п'ять десятих відсотка",
        "1800-х років": "тисяча вісьмисотих років",
        "20-ти років": "двадцяти років",
        "2-х": "двох",
        "5-й": "п'ятий",
        "3-го": "третього",
        "53-річний Куомо": "п'ятдесятитрьохрічний Куомо",
    },
    "ro": {
        "10 000 de oameni": "zece mii de oameni",
        "30.000 de": "treizeci de mii de",
        "6,5.": "șase virgulă cinci.",
        "6.5": "șase virgulă cinci",
        "1.234,5": "o mie două sute treizeci și patru virgulă cinci",
        "35mm": "treizeci și cinci mm",
        "al 2-lea": "al doilea",
        "a 5-a": "a cincea",
        "1%": "un procent",
        "2%": "două procente",
        "20%": "douăzeci de procente",
        "21%": "douăzeci și unu de procente",
        "112%": "o sută douăsprezece procente",
    },
    "vi": {
        "30.000 con": "ba mươi nghìn con",
        "2,4": "hai phẩy bốn",
        "20%": "hai mươi phần trăm",
        "thứ 2": "thứ hai",
        "năm 2024": "năm hai nghìn không trăm hai mươi tư",
    },
    "ta": {
        "1967இல்": "ஆயிரத்து தொள்ளாயிரத்து அறுபத்து ஏழில்",
        "1537ல்": "ஆயிரத்து ஐநூற்று முப்பத்து ஏழில்",
        "5வது": "ஐந்தாவது",
        "2-வது": "இரண்டாவது",
        "5ஆம்": "ஐந்தாம்",
        "1000இல்": "ஆயிரம் இல்",
        "1,00,000": "ஒரு லட்சம்",
        "2.4Ghz": "இரண்டு புள்ளி நான்கு Ghz",
        "20%": "இருபது சதவீதம்",
    },
    "bn": {
        "৫মে": "পাঁচ মে",
        "১০০মি দৌড়": "একশো মি দৌড়",
        "৫মি.": "পাঁচ মি.",
        "২\u09df": "দ্বিতীয়",
        "৪র্থ": "চতুর্থ",
        "২০তম": "কুড়িতম",
        "৭ই মার্চ": "সাতই মার্চ",
        "৫ইঞ্চি": "পাঁচ ইঞ্চি",
        "৫টাকা": "পাঁচ টাকা",
        "১০টায়": "দশটায়",
        "২১শে": "একুশে",
        "২০শে": "বিশে",
        "১লা, ২রা, ৩রা, ৪ঠা": "প\u09af\u09bcলা, দোসরা, তেসরা, চৌঠা",
        "১প্রথম": "এক প্রথম",
        "৩ঃ২": "তিন দুই",
        "৮০২.১১এন": "আটশো দুই দশমিক এক এক এন",
        "৫টি": "পাঁচটি",
        "৫ম": "পঞ্চম",
        "20%": "কুড়ি শতাংশ",
        "12,34,567": "বারো লাখ চৌত্রিশ হাজার পাঁচশো সাতষট্টি",
    },
    "pa": {
        "1ਲਾ, 2ਜੇ, 3ਜਾ, 4ਥੇ": "ਪਹਿਲਾ, ਦੂਜੇ, ਤੀਜਾ, ਚੌਥੇ",
        "2ਜੀ, 3ਜੀ, 4ਜੀ": "ਦੋ ਜੀ, ਤਿੰਨ ਜੀ, ਚਾਰ ਜੀ",
        "1ਪਹਿਲਾ": "ਇੱਕ ਪਹਿਲਾ",
        "1,00,000": "ਇੱਕ ਲੱਖ",
        "5ਵੀਂ": "ਪੰਜਵੀਂ",
        "20%": "ਵੀਹ ਪ੍ਰਤਿਸ਼ਤ",
        "35ਮਿਲੀ": "ਪੈਂਤੀ ਮਿਲੀ",
        "5,10": "ਪੰਜ, ਦਸ",
    },
    "ur": {
        "2را": "دوسرا",
        "2دوسرا": "دو دوسرا",
        "1000ویں": "ایک ہزارویں",
        "1990ءمیں": "ایک ہزار نو سو نوے میں",
        "\u200e-5": "\u200eمنفی پانچ",
        "1990ء میں": "ایک ہزار نو سو نوے میں",
        "53سالہ": "تریپن سالہ",
        "5ویں": "پانچویں",
        "29¾ انچ": "انتیس اعشاریہ سات پانچ انچ",
        "20٪": "بیس فیصد",
    },
    "fa": {
        "\u200f−5": "\u200fمنفی پنج",
        "۴۰٬۰۰۰ نفر": "چهل هزار نفر",
        "۲٫۵": "دو ممیز پنج",
        "20٪": "بیست درصد",
        "٪۲۰": "بیست درصد",
        "11:35 بعدازظهر": "یازده سی و پنج بعدازظهر",
        "1990، به": "یک هزار و نهصد و نود، به",
    },
}


@pytest.mark.parametrize(
    ("lang", "text", "spoken"),
    [(lang, text, spoken) for lang, cases in CASES.items() for text, spoken in cases.items()],
)
def test_forms_of_one_language(lang: str, text: str, spoken: str) -> None:
    assert spell_out_numbers(text, lang) == spoken


@pytest.mark.parametrize("lang", LANGUAGES)
def test_a_minus_is_told_from_a_dash(lang: str) -> None:
    say = {number: _plain(words) for number, words in TABLE[lang].items()}
    minus, seven, three = say["-7"], say["7"], say["3"]
    for before, after in [
        ('"', '"'),
        ("«", "»"),
        ("[", "]"),
        ("~", ""),
        ("\u200e", ""),
        ("\u200f", ""),
        ("... ", ""),
        ("...", ""),
        (" \u201c", "\u201d"),
    ]:
        assert spell_out_numbers(f"{before}-7{after}", lang) == f"{before}{minus}{after}"
    assert spell_out_numbers("-7–-7", lang) == f"{minus} - {minus}"
    for before in ("COVID", "«A»", '"A"', "(a)"):
        assert spell_out_numbers(f"{before}-7", lang) == f"{before}-{seven}"
    assert spell_out_numbers("3-7", lang) == f"{three} - {seven}"


@pytest.mark.parametrize("lang", LANGUAGES)
def test_dots_that_do_not_group_thousands(lang: str) -> None:
    def each(*numbers: int) -> str:
        return " ".join(spell_out_numbers(str(number), lang) for number in numbers)

    assert spell_out_numbers("192.168.100.200", lang) == each(192, 168, 100, 200)
    assert spell_out_numbers("28.07.988", lang) == each(28, 0, 7, 988)
    assert spell_out_numbers("08.30", lang) == each(0, 8, 30)
    assert spell_out_numbers("1.000.000", lang) == each(1000000)
    assert spell_out_numbers(".5", lang) == spell_out_numbers("0.5", lang)
    assert spell_out_numbers("...5", lang) == f"...{each(5)}"


def test_an_unknown_language_is_refused() -> None:
    with pytest.raises(ValueError, match="no spelling rules"):
        spell_out_numbers("7", "en")
