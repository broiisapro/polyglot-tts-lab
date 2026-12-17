# Scaling curve (Phase 3)

Phase 3 trains each language at larger training budgets (for example 10 h and
20 h) on a cloud GPU and compares CER against the 3 h main run. This document
describes the scaling result files and how they reach `results/REPORT.md`;
the cloud runner steps are described below once the runner is wired.

## Scaling result files

Each extra budget writes `results/scaling/<lang>-<hours>h.json`, for example
`results/scaling/pa-10h.json` and `results/scaling/pa-20h.json`. The file is
validated by `ScalingPoint` (`polyglot_tts.eval.scaling`):

| Field | Type | Meaning |
| --- | --- | --- |
| `schema_version` | int | currently `1` |
| `language` | str | target language code (`pa`, `ta`, `bn`, `ur`, `fa`, `uk`, `vi`, `ro`) |
| `train_hours` | float > 0 | training data budget in hours; must match the filename |
| `steps` | int ≥ 0 | training steps at this budget |
| `provider` | str | compute provider (e.g. `modal`) |
| `gpu` | str | GPU model (e.g. `A100 40GB`) |
| `cost_usd` | float ≥ 0 | money spent on this run in USD |
| `eval_summary` | `EvalSummary` | full evaluation summary of this budget's fine-tuned model (same schema as `results/eval/<lang>.json`) |

File-name validation is strict: the stem must be `<language>-<hours>h`, the
language and `train_hours` must equal the fields inside the file, the embedded
`eval_summary.lang` must match, and the summary must contain an `ft` system.
Unknown extra fields are rejected. Duplicate points for the same language and
hours are rejected.

The 3 h point is **not** stored under `results/scaling/`: it is the main
evaluation result in `results/eval/<lang>.json` (FR-1.15/FR-1.16). The report
links to that file instead of duplicating it. If a scaling file happens to use
the same hours as the main evaluation result, the main result wins and the
duplicate point is skipped.

## Report

`ptl report --scaling` (and `ptl report`, which includes the section
automatically whenever `results/scaling/*.json` files exist) adds a
`## CER vs training hours` section to `results/REPORT.md`:

- a table with one row per language and training budget: language, hours,
  fine-tuned CER, steps, provider, GPU, cost in USD, and a relative link to the
  source JSON (`eval/<lang>.json` for the main 3 h point, `scaling/<file>` for
  extra budgets);
- a `### Curve` list per language, for example
  `- pa: 3 h 0.160 → 10 h 0.120 → 20 h 0.100`.

Languages without scaling files do not appear in the section, and when no
scaling files exist the section is omitted entirely. Rows are ordered by the
project language order and then ascending training hours. `ptl report --check`
covers the section: editing a scaling file without regenerating `REPORT.md`
fails the check.

## Nested training subsets and available hours

For the curve to compare like with like, each larger training budget must
contain the smaller budget's data. `ptl data prep-cv --train-hours <hours>`
builds that nested subset for a Common Voice language:

- **Same val set for every budget.** Whole val speakers are chosen once from
  all cheap-filtered candidates by the seeded few-clips-first rule
  (`max(20, round(0.02 × candidates))` clips, leaving at least one candidate
  for train) and their clips are scored first, so the UTMOS-filtered val rows
  are identical no matter which `--train-hours` value is requested. Train never
  contains a val speaker.
- **Nested train sets.** Main candidates are ordered in a fixed round-robin
  sequence: round 0 holds every train speaker's first clip, round 1 every
  speaker's second clip, and so on (speakers ordered by seeded shuffle then
  clip count, clips within a speaker in seeded candidate order). UTMOS scores
  this sequence in order until the passing clips cover twice the requested
  hours (`2 × train_hours`), so a larger budget's passing list extends the
  smaller budget's list as a prefix. The per-speaker cap is the same rule at
  every budget, `max(1, floor(max_speaker_share × clips_needed))` with
  `clips_needed` based on the mean cheap-filtered candidate duration; a clip in
  round `r` is eligible only while `r < cap`, and the cap grows monotonically
  with hours. The trained set is the duration prefix of the passing list ending
  at the requested hours, so for `3 ≤ 10 ≤ 20` the train sets satisfy
  `train(3 h) ⊂ train(10 h) ⊂ train(20 h)` deterministically (same seed and
  salt give byte-identical manifests), and the per-speaker cap holds in every
  subset.
- When the archive does not hold enough clips to reach the requested hours,
  train takes every eligible clip and reports the actual `hours` (capped at
  what is available).

Without `--train-hours`, `ptl data prep-cv` keeps its original single-budget
behaviour and output format.

For FLEURS-source languages (`pa`, `ta`, `bn`, `ur`, `fa`, `vi`), FLEURS train
holds only about 5–10 h, so larger budgets are capped at the available hours.
`ptl data build --train-hours <hours>` accepts a budget, never exceeds the
available filtered clips, writes the actual train/val manifests plus an
`available_hours.json` sidecar in `data/processed/<lang>/`, and prints
`available_hours=<h>` on its result line. `ptl data stats --available` reports
the maximum available training hours per language:

```
pa available_hours=6.1200 source=fleurs-train
uk available_hours=2.0500 source=manifests
```

The sidecar is preferred; otherwise a FLEURS-source language can be scanned
from a FLEURS train parquet, and every language falls back to the total hours
of its built manifests (`source=manifests`).
