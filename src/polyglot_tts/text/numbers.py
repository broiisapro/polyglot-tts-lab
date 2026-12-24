"""Write the numbers in a sentence as words, before it's spoken.

The training sentences have no digits, so a sentence with digits comes out
garbled. `spell_out_numbers` replaces every number and leaves all other text as
it is; a text without digits is returned unchanged. The words come from CLDR's
rules (see `spellout.py`); `cldr/README.md` lists what is read how, and where the
text doesn't show the gender or case and the plainest form is used.
"""

from __future__ import annotations

import re
import unicodedata

from polyglot_tts.text.normalize import normalize_source_text
from polyglot_tts.text.spellout import (
    MAX_DIGITS,
    NUMBERING,
    SpelloutRules,
    load_rules,
    plural_category,
)

# CLDR's thousands separators. A comma or full stop that can't be one is a
# decimal mark, except between numbers in the languages that write 2.5: a list.
GROUP_MARK = {lang: "," for lang in ("pa", "ta", "bn", "ur", "fa")}
GROUP_MARK |= {lang: "." for lang in ("uk", "vi", "ro")}
LAKHS = {"pa", "ta", "bn", "ur"}  # "12,34,567"
SPACE_GROUPS = {"uk", "ro"}  # "30 000", also with an ordinary space

FRACTIONS = {"¼": "25", "½": "5", "¾": "75", "⅛": "125", "⅜": "375", "⅝": "625", "⅞": "875"}

# CLDR's unit names (concentr-percent). It has only the sign for Vietnamese.
PERCENT = {
    "pa": {"other": "ਪ੍ਰਤਿਸ਼ਤ"},
    "ta": {"other": "சதவீதம்"},
    "bn": {"other": "শতাংশ"},
    "ur": {"other": "فیصد"},
    "fa": {"other": "درصد"},
    "vi": {"other": "phần trăm"},
    "uk": {"one": "відсоток", "few": "відсотки", "many": "відсотків", "other": "відсотка"},
    "ro": {"one": "procent", "few": "procente", "other": "de procente"},
}

_ORDINAL = "%spellout-ordinal-"
_GENITIVE = "%spellout-cardinal-masculine-genitive"
UK_YEAR = {"рік": "masculine", "року": "masculine-genitive", "році": "masculine-locative"}
# Where an ending written after the digits is looked up: "3-тя" is the first of
# these that ends in "тя".
ORDINALS = {
    "uk": [
        _ORDINAL + form
        for form in (
            "masculine",
            "masculine-genitive",
            "masculine-locative",
            "feminine",
            "feminine-genitive",
            "feminine-accusative",
            "feminine-instrumental",
            "feminine-locative",
            "neuter",
            "plural",
            "plural-genitive",
            "masculine-instrumental",
            "plural-instrumental",
        )
    ],
    "pa": [_ORDINAL + form for form in ("masculine", "masculine-oblique", "feminine")],
    "ur": [_ORDINAL + form for form in ("masculine", "masculine-oblique", "feminine")],
    "bn": ["%spellout-ordinal"],
}
RO_ENDINGS = {"lea": "%%ordinal-masculine-body", "a": "%%ordinal-feminine-body"}
# Bengali endings written onto the number word; other letters become a word of
# their own.
# Days of the month that aren't in CLDR's rules.
BN_DATES = {
    "1লা": "প\u09af\u09bcলা",
    "2রা": "দোসরা",
    "3রা": "তেসরা",
    "4ঠা": "চৌঠা",
    "20শে": "বিশে",
}
BN_JOINED = re.compile("(?:টি|টা|জন)(?:র|\u09df|\u09af\u09bc|তে|কে|ের|ই|ও)?|ই")
# A Tamil number word that ends in short u loses it before a vowel.
TA_ENDINGS = {"வது": "ாவது", "ல்": "ில்", "இ": "ி", "ஆ": "ா", "ஐ": "ை", "உ": "ு", "ஏ": "ே"}
UR_YEAR_MARK = "ء"  # "1990ء", written after a year and not spoken

_SPACE = "\u00a0\u202f\u2009"
_HYPHENS = "-\u2010\u2011"
_DASH = "-\u2010\u2011\u2012\u2013\u2014\u2212"
_FRACTION = "".join(FRACTIONS)


def _number_pattern(lang: str) -> re.Pattern[str]:
    space = f"[{_SPACE} ]" if lang in SPACE_GROUPS else f"[{_SPACE}]"
    number = (
        rf"(?:\d{{1,3}}(?:{space}\d{{3}})+(?!\d)(?:[.,٫]\d+)?"
        rf"|(?<![^\s(\[\-\u2212])\.\d+"
        rf"|\d+(?:[.,٫٬]\d+)*)[{_FRACTION}]?"
    )
    return re.compile(
        rf"(?P<before>[%٪]\s?)?(?P<minus>[-\u2212])?"
        rf"(?P<numbers>{number}(?:[{_DASH}:ঃ/]{number})*)(?P<after>\s?[%٪])?"
    )


_PATTERNS = {lang: _number_pattern(lang) for lang in GROUP_MARK}


def _is_letter(char: str) -> bool:
    return unicodedata.category(char)[0] in "LM"


def _ascii_digits(text: str) -> str:
    return "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)


def _opens(text: str, index: int) -> bool:
    """Whether a dash at `index` can only be a minus, going by what's before it."""
    before = text[:index].rstrip("\u200e\u200f\u200b\u2060\ufeff")
    if not before or before[-1].isspace():
        return True
    if before[-1] in "\"'":
        return _opens(text, len(before) - 1)
    category = unicodedata.category(before[-1])
    return before[-1] not in "%٪°" and category[0] not in "LMN" and category not in ("Pe", "Pf")


def _is_grouped(groups: list[str], lang: str) -> bool:
    """Whether the digits are grouped in thousands, or in lakhs where that's usual."""
    first, *middle, last = groups
    if first.startswith("0") or len(last) != 3 or len(first) > 3:
        return False
    return all(len(g) == 3 for g in middle) or (
        lang in LAKHS and len(first) <= 2 and all(len(g) == 2 for g in middle)
    )


def _is_address(groups: list[str]) -> bool:
    """192.168.100.200, which looks like billions."""
    return len(groups) == 4 and all(int(g) <= 255 for g in groups) and any(map(int, groups[1:]))


class _Speller:
    def __init__(self, lang: str) -> None:
        self.lang = lang
        self.rules: SpelloutRules = load_rules(lang)

    def whole(self, digits: str, ruleset: str = NUMBERING) -> str:
        if (len(digits) > 1 and digits[0] == "0") or len(digits) > MAX_DIGITS:
            return self.rules.digits(digits)
        return self.rules.whole(int(digits), ruleset)

    def decimal(self, whole: str, places: str) -> str:
        if len(whole) > MAX_DIGITS:
            return self.rules.digits(whole + places)
        return self.rules.decimal(int(whole), places)

    def number(self, text: str) -> tuple[str, str | None]:
        """The words for one number, and its digits if it's a whole number."""
        text = re.sub(f"[ {_SPACE}]", "", text)
        if text[-1] in FRACTIONS:
            whole = text[:-1]
            if not whole.isdigit():
                return f"{self.number(whole)[0]} {text[-1]}", None
            return self.decimal(whole, FRACTIONS[text[-1]]), None
        if text[0] == ".":
            return self.decimal("0", text[1:]), None
        groups, marks = re.split("[.,٫٬]", text), re.findall("[.,٫٬]", text)
        if not marks:
            return self.whole(text), text
        mark, last = marks[0], marks[-1]
        padded = len(groups[0]) > 1 and groups[0][0] == "0"  # a time or date: 08.30
        if len(set(marks)) == 1:
            joined = "".join(groups)
            own = mark in (GROUP_MARK[self.lang], "٬") or (mark == "," and len(marks) > 1)
            grouping = (own and not (mark == "." and _is_address(groups))) or not any(
                map(int, groups[1:])
            )
            if mark != "٫" and grouping and _is_grouped(groups, self.lang):
                return self.whole(joined), joined
            is_list = mark == "," == GROUP_MARK[self.lang]
            if len(marks) == 1 and not is_list and not padded:
                return self.decimal(*groups), None
        elif (
            marks.count(last) == 1
            and len(set(marks[:-1])) == 1
            and _is_grouped(groups[:-1], self.lang)
        ):
            return self.decimal("".join(groups[:-1]), groups[-1]), None
        words = self.whole(groups[0])
        for mark, group in zip(marks, groups[1:], strict=True):
            words += (", " if mark == "," else " ") + self.whole(group)
        return words, None

    def run(self, text: str) -> tuple[list[str], str | None]:
        """The words for numbers joined by dashes, colons or slashes."""
        words: list[str] = []
        whole: str | None = None
        for index, part in enumerate(re.split(f"[{_DASH}]", text)):
            if index:
                words.append("-")
            pieces = re.split("[:ঃ/]", part)
            if re.fullmatch(r"\d{1,2}(?:[:ঃ]00)+", part):
                pieces = pieces[:1]  # on the hour
            for piece in pieces:
                said, whole = self.number(piece)
                words.append(said)
        return words, whole

    def percent(self, whole: str | None) -> tuple[str | None, str]:
        """The rule set for a number of percent, if not the usual one, and the word."""
        forms = PERCENT[self.lang]
        count = int(whole) if whole else 0
        word = forms.get(plural_category(count, self.lang, decimal=whole is None), forms["other"])
        if self.lang == "ro" and count % 10 == 2:
            return "%spellout-cardinal-feminine", word
        if self.lang == "ro" and count == 1:
            return "%spellout-cardinal-neuter", word
        return None, word

    def ending(self, said: str, whole: str, rest: str) -> tuple[str, int]:
        """Join `said` with what follows it; also how much of `rest` that used."""
        lang = self.lang
        if lang == "ur" and rest.startswith(UR_YEAR_MARK):
            return said, len(UR_YEAR_MARK)
        if lang == "ro" and (ending := re.match(r"-(lea|a)(?!\w)", rest)):
            return self.whole(whole, RO_ENDINGS[ending[1]]), ending.end()
        hyphen = int(rest[:1] != "" and rest[:1] in _HYPHENS)
        if lang == "ta" and said.endswith("ு"):
            for letters, sign in TA_ENDINGS.items():
                if rest.startswith(letters, hyphen):
                    return said[:-1] + sign, len(letters) + hyphen
        if lang == "uk":
            year = re.match(r"\s+(рік|року|році)(?!\w)", rest)
            if year and len(whole) == 4 and 1000 <= int(whole) < 2100:
                return self.whole(whole, _ORDINAL + UK_YEAR[year[1]]), 0
            if not hyphen:
                return said, 0
        end = hyphen
        while end < len(rest) and _is_letter(rest[end]):
            end += 1
        letters = normalize_source_text(rest[hyphen:end], lang)
        if letters and lang in ORDINALS and (words := self._with_ending(said, whole, letters)):
            return words, end
        return said, 0

    def _with_ending(self, said: str, whole: str, letters: str) -> str | None:
        """The form of the number that ends in `letters`, as in "3-тя" or "5ਵੀਂ"."""
        if self.lang == "bn":
            if date := BN_DATES.get(whole + letters):
                return date
            if BN_JOINED.fullmatch(letters):
                return said + letters
            if letters == "শে" and said.endswith("শ"):  # days of the month from 19
                return said + "ে"
        elif self.lang == "uk":
            if letters != letters.lower():  # "5-А клас"
                return None
            if letters[-1] in "их" and (words := self.whole(whole, _GENITIVE)).endswith(letters):
                return words  # "20-ти", "2-х"
        elif self.lang == "pa" and letters == "ਜੀ":  # "3ਜੀ" is also 3G
            return None
        for ruleset in ORDINALS[self.lang]:
            # "5-у" is "п'яту"; the locative would be written "5-му".
            if len(letters) == 1 and ruleset.endswith("masculine-locative"):
                continue
            if (words := self.whole(whole, ruleset)).endswith(letters):
                return None if words == letters else words
        if self.lang == "uk" and len(letters) > 3 and int(whole) < 1000 and whole[0] != "0":
            return self.rules.whole(int(whole), "%%prefixconjoined") + letters
        return None


def spell_out_numbers(text: str, lang: str) -> str:
    """`text` with every number written as words in `lang`."""
    if lang not in _PATTERNS:
        raise ValueError(f"no spelling rules for language {lang!r}")
    if not any(char.isdecimal() for char in text):
        return text
    speller = _Speller(lang)
    out: list[str] = []
    at = 0
    while found := _PATTERNS[lang].search(text, at):
        start = found.start()
        minus = found["minus"] is not None
        if minus and not found["before"] and not _opens(text, start):
            minus, start = False, start + 1
        between = text[at:start]
        if out and between == "":
            between = " "
        elif out and between in _DASH:
            between = " - "
        elif start and _is_letter(text[start - 1]):
            between += " "
        out.append(between)
        at = found.end()
        words, whole = speller.run(_ascii_digits(found["numbers"]))
        used = 0
        if found["before"] or found["after"]:
            ruleset, percent = speller.percent(whole)
            if ruleset and whole:
                words[-1] = speller.whole(whole, ruleset)
            words.append(percent)
        elif whole is not None:
            words[-1], used = speller.ending(words[-1], whole, text[at:])
            at += used
        if minus:
            words[0] = speller.rules.negative(words[0])
        out.append(" ".join(words))
        # A Tamil ending can be the first part of a longer one, all others are whole.
        if text[at : at + 1].isalpha() and not (lang == "ta" and used):
            out.append(" ")
    return "".join([*out, text[at:]])
