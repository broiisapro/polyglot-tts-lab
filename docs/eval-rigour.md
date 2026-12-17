# Evaluation rigour

This document records the scoring methods used by the evaluation harness beyond
the baseline FLEURS CER/WER pipeline.

## Code-switching evaluation (FR-2.4)

### Set format

Each language has a JSONL file at `data/eval/codeswitch/<code>.jsonl` with one
sentence per line:

| Field | Meaning |
| --- | --- |
| `utt_id` | Unique utterance id within the language |
| `text` | Sentence text with every English span wrapped in `<en>...</en>` |
| `status` | `reviewed` or `needs_review` |
| `reviewer` | Name or id of the native speaker who checked the row (`null` while pending) |
| `licence` | Always `CC-BY-4.0` |

Example row:

```json
{"utt_id": "cs_pa_0001", "text": "ਮੈਨੂੰ <en>wifi password</en> ਦੱਸੋ।", "status": "reviewed", "reviewer": "native-pa-1", "licence": "CC-BY-4.0"}
```

Markup rules enforced when the set is loaded:

- `<en>` and `</en>` must be balanced, not nested, and spans must be non-empty.
- Every row must contain at least one English span.
- `utt_id` values must be unique.
- `licence` must be `CC-BY-4.0`; unknown fields are rejected.

The plain sentence with the tags removed (the English words stay in place) is
sent to the synthesizer. There is no ground-truth audio for code-switched
sentences, so `gt` is never scored; the result covers `base` and `ft`.

### Review gate

`ptl eval --set codeswitch --lang <code>` refuses to run when any row still has
`status: needs_review`. Passing `--allow-unreviewed` evaluates the set anyway
and records the choice in `results/codeswitch/<code>.json` as
`"allow_unreviewed": true` alongside `"n_unreviewed"`; a fully reviewed run
records `false` and `0`.

### Scoring

1. **Normalisation.** The plain reference sentence and the forced-language ASR
   hypothesis both go through `polyglot_tts.text.normalize.normalize_for_eval`
   (NFC, lowercase, punctuation/symbol removal, whitespace collapse, and the
   Urdu/Persian yeh/kaf mapping).
2. **Full-sentence CER.** Character edits over the whole normalised sentence,
   pooled across utterances as total edits divided by total reference
   characters.
3. **English-span CER.** Each English span is normalised on its own and located
   in order inside the normalised full sentence; overlapping or unfindable
   spans are a hard error. The hypothesis is aligned to the reference at the
   character level with a unit-cost Levenshtein dynamic program (substitution,
   insertion and deletion each cost 1). Backtracking prefers a diagonal
   match/substitution on ties, then a reference deletion, then a hypothesis
   insertion, so equal-cost alignments are deterministic. For each span region
   `[start, end)` in the reference, the alignment columns from the first to the
   last column that consumes a reference character in `[start, end)` form the
   aligned span region: every reference character of the span must appear
   there, and hypothesis insertions strictly inside the region are included
   while insertions before the first or after the last span character are not.
   A column counts as an edit when it is a substitution, a reference deletion
   or a hypothesis insertion. Span CER is total span edits divided by total
   span reference characters across all spans of all utterances, reported as
   `english_cer` with `english_chars` and `spans` counts.

This means a hypothesis that inserts or shifts words *around* a span does not
penalise the span, while any change inside the span words does; scoring the
span against the whole-sentence position or a raw substring match would get
one of those cases wrong.

### Output and report

`ptl eval --set codeswitch --lang <code>` writes
`results/codeswitch/<code>.json` (`CodeSwitchResult`):

- `lang`, `n_utts`, `allow_unreviewed`, `n_unreviewed`
- `asr`, `voice_id`, `adapter`, `base_model`, `git_sha`, `created_at`
- `systems.base` / `systems.ft`, each with `cer`, `english_cer`,
  `english_chars`, `spans`

`ptl report` adds a `## Code-switching` table to `results/REPORT.md` whenever
such files exist (language, utterance count, base and ft full and English-span
CER, review status); `ptl report --check` covers the table because it is part
of the deterministic render.
