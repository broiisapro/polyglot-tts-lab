# How numbers are written as words

`<lang>.txt` holds rule sets from Unicode's [CLDR 49.1](https://github.com/unicode-org/cldr/tree/release-49-1/common/rbnf), copied unchanged: the ones [`numbers.py`](../numbers.py) uses and the ones those refer to. [`spellout.py`](../spellout.py) reads them. The rules are under the [Unicode licence](LICENSE).

The step is off by default. `spell_out_numbers: true` in the model settings turns it on for everything that speaks. The recogniser's text and the reference text are scored as they are: this step doesn't touch them. A text without digits isn't changed at all.

## What is read how

| Written | Said |
|---|---|
| `1967`, `१९६७`, `۱۹۶۷` | the number; digits of every script count |
| `40,000`, `30.000`, `30 000`, `1,00,000` | one number, with the language's own separator, no-break spaces, or `000` after any separator |
| `2.4`, `6,5`, `29¾` | a decimal with all its places; fractions such as ½ as decimals |
| `20%`, `20٪` | the number and CLDR's word for percent |
| `10:35`, `3:2`, `7/11`, `1.2.3` | the numbers one after the other; `10:00` is just the hour |
| `10-60` | both numbers with a dash between them |
| `-7` | with the language's word for minus |
| `007`, more than 18 digits | digit by digit |
| `M16`, `35mm` | the number and the letters as separate words |

## Where the text doesn't show the form

The plainest form is used: the one CLDR gives for counting.

- **Ukrainian and Romanian** numbers don't agree with the noun's gender or case ("два", also before a feminine noun). The exceptions are the ones the text does show: Ukrainian years before "рік", "року" and "році", Ukrainian endings such as `1800-х`, `20-ти` and `53-річний`, and Romanian `2-lea` and `5-a`.
- **Tamil** uses the counting form ("ஒன்று", not "ஒரு"). A case ending written onto the digits is joined to the word ("1967இல்" → "… ஏழில்").
- **Bengali** ordinals such as `৫ম` use CLDR's ordinals. Endings such as `৫টি`, and Punjabi `5ਵੀਂ` and Urdu `5ویں`, are joined to the plain number.
- **Years** are read as whole numbers, as CLDR does, in every language; "nineteen hundred" forms aren't used.
- **Times** get no word for hour or minute, because the sentence often has one already.
- **Persian** ordinals (`5م`) aren't handled: the letter stays a word of its own.
- **Currency signs** and units stay as they are written.
- **Vietnamese** "phần trăm" for percent isn't from CLDR, which has only the sign.

No speaker of these languages has checked the sentences yet. The plain numbers were compared with ICU 79.1 (CLDR 49), which has its own reader for the same rules.
