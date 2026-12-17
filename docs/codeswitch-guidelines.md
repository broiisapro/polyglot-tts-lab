# Code-switch sentence guidelines

The code-switching evaluation sets live in `data/eval/codeswitch/<code>.jsonl`
for Punjabi (`pa`), Urdu (`ur`) and Tamil (`ta`). Each set has 40 everyday
voice-assistant and conversation sentences (6–20 words) with the English
parts wrapped in `<en>...</en>` (optionally with a native-script spelling via
`<en alt="...">`), for example:

```json
{"utt_id": "cs_pa_0001", "text": "ਮੈਨੂੰ ਸੱਤ ਵਜੇ ਦਾ <en alt=\"ਅਲਾਰਮ\">alarm</en> ਲਾਓ।", "status": "needs_review", "reviewer": null, "licence": "CC-BY-4.0"}
```

Every sentence is an **initial draft** with `status: needs_review`. A native
speaker must check each row before evaluation uses the set without the
`--allow-unreviewed` override. Rows are released under CC-BY-4.0, and the
reviewer id recorded in `reviewer` is published with the set, so use a name
or handle the reviewer is comfortable publishing.

## What a native speaker checks

For every row, answer three questions with `yes` or `no`:

1. **Natural (`natural`)** — would a native speaker actually say this sentence
   in everyday conversation or to a voice assistant? The English words should
   be the kind of tech words, brand-free nouns and short phrases real speakers
   code-switch with (for example `wifi password`, `alarm`, `video call`,
   `screenshot`), not a translated or forced phrase.
2. **Spelling and script (`spelling_ok`)** — is the sentence written correctly
   in the target script (Gurmukhi for Punjabi, Urdu script for Urdu, Tamil
   script for Tamil) with the right spelling, grammar, spacing and punctuation?
   English spans should use normal English spelling.
3. **Span marking (`spans_ok`)** — are the English parts marked correctly?
   Every English word or phrase must be inside `<en>...</en>`; native words
   must stay outside the tags; no tag may be empty, nested or left open.

If any answer is `no`, write what needs changing in `notes` (for example
"spelling of …", "this English word is unnatural", "span starts one word too
late"). A row only becomes `reviewed` when all three answers are `yes` and a
reviewer is named, so a `no` row correctly stays pending until its sentence is
fixed.

## Option 1: fill the review CSV and import it (recommended)

Each language has a pre-generated `data/eval/codeswitch/review-<code>.csv`
with these columns:

| Column | Who fills it | Value |
| --- | --- | --- |
| `utt_id` | do not change | row id such as `cs_pa_0001` |
| `text` | do not change | exact marked-up sentence for reading in context |
| `natural` | reviewer | `yes` or `no` |
| `spelling_ok` | reviewer | `yes` or `no` |
| `spans_ok` | reviewer | `yes` or `no` |
| `reviewer` | reviewer | name or handle to publish with the set |
| `notes` | reviewer | free text for anything marked `no` (optional) |

1. Open the CSV in any spreadsheet or text editor. Keep the header names and
   the `utt_id` / `text` columns unchanged; changing `text` makes the import
   refuse the file (text corrections are made in the JSONL instead, see
   below).
2. Fill the three yes/no columns, the reviewer name and notes, then save as a
   UTF-8 CSV with the same filename.
3. Apply it from the repository root:

   ```bash
   uv run ptl data codeswitch-import --lang pa
   ```

   The command defaults to `data/eval/codeswitch/review-pa.csv` and
   `data/eval/codeswitch/pa.jsonl`; `--csv` and `--jsonl` override them. It
   prints `CODESWITCH IMPORT pa reviewed=<n> remaining=<m>`. Rows with all
   three answers `yes` and a reviewer become `"status": "reviewed"` with
   `"reviewer": "<reviewer>"`; every other row stays `needs_review`.
   Re-running the same CSV is idempotent, a later corrected CSV can update
   the reviewer or add newly approved rows, and a later CSV with any `no` for
   a previously reviewed row moves it back to `needs_review` with `reviewer`
   cleared. A CSV with an unknown or duplicate
   `utt_id`, a changed `text`, an invalid answer, or an all-`yes` row without
   a reviewer is rejected and leaves the JSONL untouched.

## Option 2: edit the JSONL directly

Edit `data/eval/codeswitch/<code>.jsonl` directly when you want to fix a
sentence. Keep one JSON object per line with exactly `utt_id`, `text`,
`status`, `reviewer` and `licence`:

- fix the text, keeping the `<en>...</en>` markup valid and non-empty;
- set `"status": "reviewed"`, `"reviewer": "<name or handle>"` and keep
  `"licence": "CC-BY-4.0"`;
- keep `utt_id` unchanged.

Rows with `needs_review` still block the default evaluation run:

```bash
uv run ptl eval --set codeswitch --lang pa
# refused while any row is needs_review; --allow-unreviewed evaluates anyway
# and records allow_unreviewed: true in results/codeswitch/pa.json
```

`ptl eval --set codeswitch` scores full-sentence CER and English-span CER for
base and fine-tuned systems; the method is written up in
`docs/eval-rigour.md` and the result table appears in `results/REPORT.md`.
