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
UK_ENDINGS = {
    **dict.fromkeys(("й", "ий"), _ORDINAL + "masculine"),
    **dict.fromkeys(("го", "ого"), _ORDINAL + "masculine-genitive"),
    **dict.fromkeys(("му", "ому"), _ORDINAL + "masculine-locative"),
    **dict.fromkeys(("а", "та", "ша", "га"), _ORDINAL + "feminine"),
    **dict.fromkeys(("ї", "ої"), _ORDINAL + "feminine-genitive"),
    **dict.fromkeys(("е", "те", "ше", "ге"), _ORDINAL + "neuter"),
    **dict.fromkeys(("і", "ті", "ні"), _ORDINAL + "plural"),
    **dict.fromkeys(("х", "их"), _ORDINAL + "plural-genitive"),
    **dict.fromkeys(("ти", "ми", "ох", "ьох"), _GENITIVE),
}
RO_ENDINGS = {"lea": "%%ordinal-masculine-body", "a": "%%ordinal-feminine-body"}
BN_ORDINAL = re.compile("(?:ম|য়|র্থ|ষ্ঠ|তম)(?!\\w)")
# Endings written onto the number word; other letters become a word of their own.
JOINED = {
    "pa": re.compile("ਵ(?:ਾਂ|ੀਂ|ੇਂ)"),
    "ur": re.compile("و(?:اں|یں)"),
    "bn": re.compile("টি|টা|জন|ই(?!\\w)"),
}
# A Tamil number word that ends in short u loses it before a vowel.
TA_ENDINGS = {"வது": "ாவது", "ல்": "ில்", "இ": "ி", "ஆ": "ா", "ஐ": "ை", "உ": "ு", "ஏ": "ே"}
UR_YEAR_MARK = "ء"  # "1990ء", written after a year and not spoken

_SPACE = "\u00a0\u202f\u2009"
_DASH = "-\u2010\u2011\u2012\u2013\u2014\u2212"
_FRACTION = "".join(FRACTIONS)


def _number_pattern(lang: str) -> re.Pattern[str]:
    space = f"[{_SPACE} ]" if lang in SPACE_GROUPS else f"[{_SPACE}]"
    number = (
        rf"(?:\d{{1,3}}(?:{space}\d{{3}})+(?!\d)(?:[.,٫]\d+)?"
        rf"|\d+(?:[.,٫٬]\d+)*)[{_FRACTION}]?"
    )
    return re.compile(
        rf"(?P<before>[%٪]\s?)?(?P<minus>(?<![^\s(%٪])[-\u2212])?"
        rf"(?P<numbers>{number}(?:[{_DASH}:ঃ/]{number})*)(?P<after>\s?[%٪])?"
    )


_PATTERNS = {lang: _number_pattern(lang) for lang in GROUP_MARK}


def _is_letter(char: str) -> bool:
    return unicodedata.category(char)[0] in "LM"


def _ascii_digits(text: str) -> str:
    return "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)


def _is_grouped(groups: list[str]) -> bool:
    """Whether the digits are grouped in thousands, or in lakhs and crores."""
    first, *middle, last = groups
    if first.startswith("0") or len(last) != 3 or len(first) > 3:
        return False
    return all(len(g) == 3 for g in middle) or (
        len(first) <= 2 and all(len(g) == 2 for g in middle)
    )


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
        groups, marks = re.split("[.,٫٬]", text), re.findall("[.,٫٬]", text)
        if not marks:
            return self.whole(text), text
        joined = "".join(groups)
        if len(set(marks)) == 1:
            mark = marks[0]
            grouping = len(marks) > 1 or mark in (GROUP_MARK[self.lang], "٬") or groups[-1] == "000"
            if mark != "٫" and grouping and _is_grouped(groups):
                return self.whole(joined), joined
            is_list = mark == "," == GROUP_MARK[self.lang]
            if len(marks) == 1 and not is_list:
                return self.decimal(*groups), None
        elif marks.count(marks[-1]) == 1 and len(set(marks[:-1])) == 1 and _is_grouped(groups[:-1]):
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
        if lang == "uk":
            return self._ukrainian(said, whole, rest)
        if lang == "ro" and (ending := re.match(r"-(lea|a)(?!\w)", rest)):
            return self.whole(whole, RO_ENDINGS[ending[1]]), ending.end()
        if lang == "bn" and (ending := BN_ORDINAL.match(rest)):
            return self.whole(whole, "%spellout-ordinal"), ending.end()
        if lang == "ur" and rest.startswith(UR_YEAR_MARK):
            return said, len(UR_YEAR_MARK)
        if lang == "ta" and said.endswith("ு"):
            hyphen = rest[:1] == "-"
            for letters, sign in TA_ENDINGS.items():
                if rest.startswith(letters, hyphen):
                    return said[:-1] + sign, len(letters) + hyphen
        if lang in JOINED and (ending := JOINED[lang].match(rest)):
            return said + ending[0], ending.end()
        return said, 0

    def _ukrainian(self, said: str, whole: str, rest: str) -> tuple[str, int]:
        year = re.match(r"\s+(рік|року|році)(?!\w)", rest)
        if year and len(whole) == 4 and 1000 <= int(whole) < 2100:
            return self.whole(whole, _ORDINAL + UK_YEAR[year[1]]), 0
        ending = re.match(rf"[{_DASH}]([^\W\d_]+)", rest)
        if ending is None:
            return said, 0
        letters = ending[1].lower()
        if letters == "х" and int(whole) <= 4:
            return self.whole(whole, _GENITIVE), ending.end()
        if letters in UK_ENDINGS:
            return self.whole(whole, UK_ENDINGS[letters]), ending.end()
        if len(letters) > 3 and int(whole) < 1000 and whole[0] != "0":
            return self.rules.whole(int(whole), "%%prefixconjoined") + ending[1], ending.end()
        return said, 0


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
        out.append(text[at : found.start()])
        at = found.end()
        if found.start() and _is_letter(text[found.start() - 1]):
            out.append(" ")
        words, whole = speller.run(_ascii_digits(found["numbers"]))
        if found["before"] or found["after"]:
            ruleset, percent = speller.percent(whole)
            if ruleset and whole:
                words[-1] = speller.whole(whole, ruleset)
            words.append(percent)
        elif whole is not None:
            words[-1], used = speller.ending(words[-1], whole, text[at:])
            at += used
        if found["minus"]:
            words[0] = speller.rules.negative(words[0])
        out.append(" ".join(words))
        if at < len(text) and unicodedata.category(text[at])[0] == "L":
            joined = at > found.end() and _is_letter(text[at - 1])
            if not joined or lang not in ("ta", "uk", *JOINED):
                out.append(" ")
    return "".join([*out, text[at:]])
