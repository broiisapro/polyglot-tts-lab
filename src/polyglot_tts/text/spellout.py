"""Read CLDR's spell-out rules and say a number with them.

Unicode's CLDR publishes, for each language, how numbers are written as words
(rule-based number formats, https://unicode.org/reports/tr35/tr35-numbers.html).
`cldr/<lang>.txt` holds the rule sets used here, copied unchanged. This module
reads the part of the notation those rule sets need and refuses anything else.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from importlib import resources

from polyglot_tts.config import LANGUAGES
from polyglot_tts.text.normalize import APOSTROPHE_FOLDS, normalize_source_text

NUMBERING = "%spellout-numbering"
MAX_DIGITS = 18  # CLDR's rules stop at 10^18
MAX_NAMED_DECIMALS = 11  # "... hundred-billionths"; after that, digit by digit

_PIECE = re.compile(
    r"\[(?P<some>[^|\]]*)(?:\|(?P<none>[^\]]*))?\]"
    r"|\$\(cardinal,(?P<plural>[^)]*)\)\$"
    r"|(?P<mark>[<>=])(?P<name>%[a-z%-]+)?(?P=mark)"
)


@dataclass(frozen=True)
class Rule:
    base: int
    divisor: int
    body: str


@dataclass(frozen=True)
class RuleSet:
    rules: tuple[Rule, ...]
    special: dict[str, str]

    def rule_for(self, number: int) -> Rule:
        return next(rule for rule in reversed(self.rules) if rule.base <= number)


def _divisor(base: int, radix: int) -> int:
    divisor = 1
    while divisor * radix <= base:
        divisor *= radix
    return divisor


def _parse(text: str) -> dict[str, RuleSet]:
    sets: dict[str, RuleSet] = {}
    rules: list[Rule] = []
    special: dict[str, str] = {}
    for line in [*text.splitlines(), "%end:"]:
        if line.startswith("%"):
            if sets:
                last = next(reversed(sets))
                sets[last] = RuleSet(tuple(rules), special)
            rules, special = [], {}
            sets[line.removesuffix(":")] = RuleSet((), {})
            continue
        key, _, body = line.partition(": ")
        body = body.removesuffix(";")
        base, _, radix = key.partition("/")
        if base.isdigit():
            rules.append(Rule(int(base), _divisor(int(base), int(radix or 10)), body))
        else:
            special[key] = body
    del sets["%end"]
    return sets


def plural_category(number: int, lang: str, *, decimal: bool = False) -> str:
    """CLDR's plural category, for the two languages here whose words depend on it."""
    if lang == "uk":
        if decimal:
            return "other"
        if number % 10 == 1 and number % 100 != 11:
            return "one"
        if number % 10 in (2, 3, 4) and number % 100 not in (12, 13, 14):
            return "few"
        return "many"
    if lang == "ro":
        if decimal or number == 0 or (number != 1 and 1 <= number % 100 <= 19):
            return "few"
        return "one" if number == 1 else "other"
    return "other"


class SpelloutRules:
    """The rule sets of one language."""

    def __init__(self, lang: str, text: str) -> None:
        self.lang = lang
        self.sets = _parse(text)

    def whole(self, number: int, ruleset: str = NUMBERING) -> str:
        """`number` in words, using one of the language's rule sets."""
        return self._finish(self._say(number, ruleset))

    def digits(self, digits: str) -> str:
        """Each digit on its own, for codes and very long numbers."""
        return self._finish(" ".join(self._say(int(digit), NUMBERING) for digit in digits))

    def decimal(self, whole: int, digits: str) -> str:
        """A number with the decimal places `digits`, all of them said."""
        ruleset, body = self._special(NUMBERING, "x.x")
        if whole == 0:
            body = self._find(ruleset, "0.x") or body
        if "%%fractions" in body and len(digits) > MAX_NAMED_DECIMALS:
            return f"{self.whole(whole)}, {self.digits(digits)}"

        def after_the_point(name: str | None) -> str:
            if name is None:
                return " ".join(self._say(int(digit), ruleset) for digit in digits)
            # A set of fractions: its base values are the denominators.
            unit = next(r for r in self.sets[name].rules if r.base == 10 ** len(digits))
            part = int(digits)
            return self._fill(unit.body, ruleset, part, {"<": lambda n: self._say(part, n or name)})

        return self._finish(
            self._fill(
                body,
                ruleset,
                whole,
                {"<": lambda name: self._say(whole, name or ruleset), ">": after_the_point},
            )
        )

    def negative(self, words: str) -> str:
        """The words of a number, with the language's word for minus."""
        _, body = self._special(NUMBERING, "-x")
        return self._finish(body.replace(">>", words))

    def _find(self, ruleset: str, key: str) -> str | None:
        return self.sets[ruleset].special.get(key)

    def _special(self, ruleset: str, key: str) -> tuple[str, str]:
        """The rule set that has the rule `key`, following plain references."""
        while (body := self._find(ruleset, key)) is None:
            ruleset = self.sets[ruleset].rules[0].body.strip("=")
        return ruleset, body

    def _say(self, number: int, ruleset: str) -> str:
        rule = self.sets[ruleset].rule_for(number)
        high, low = divmod(number, rule.divisor)
        body = _PIECE.sub(
            lambda piece: (
                piece[0]
                if piece["some"] is None
                else (piece["some"] if low else piece["none"] or "")
            ),
            rule.body,
        )
        return self._fill(
            body,
            ruleset,
            high,
            {
                "<": lambda name: self._say(high, name or ruleset),
                ">": lambda name: self._say(low, name or ruleset),
                "=": lambda name: self._say(number, name or ruleset),
            },
        )

    def _fill(
        self, body: str, ruleset: str, count: int, say: dict[str, Callable[[str | None], str]]
    ) -> str:
        def piece(match: re.Match[str]) -> str:
            if match["plural"] is not None:
                forms = dict(re.findall(r"(\w+)\{([^}]*)\}", match["plural"]))
                category = plural_category(count, self.lang)
                return str(forms.get(category, forms["other"]))
            return say[match["mark"]](match["name"])

        filled = _PIECE.sub(piece, body)
        if re.search(r"[<>=\[\]$#]", filled):
            raise ValueError(f"cannot read the {self.lang} rule {body!r} in {ruleset}")
        return filled

    def _finish(self, words: str) -> str:
        return normalize_source_text(words, self.lang).translate(APOSTROPHE_FOLDS)


@cache
def load_rules(lang: str) -> SpelloutRules:
    if lang not in LANGUAGES:
        raise ValueError(f"no spelling rules for language {lang!r}")
    source = resources.files("polyglot_tts.text") / "cldr" / f"{lang}.txt"
    return SpelloutRules(lang, source.read_text(encoding="utf-8"))
