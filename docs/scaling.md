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
