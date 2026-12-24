# Settings behind the published adapters

These 12 files are byte-for-byte copies of the settings used on the Apple M5. They are kept as a record; no command reads this folder.

Each file extends `_base.yaml`, which is `configs/train/_base.yaml`. To run one again, copy it into `configs/train/` first.

## Final runs

`_run_<lang>.yaml` trained the adapter for each language: fp32, at most 2500 steps, one validation check every 250 steps. The adapter with the best validation loss was kept.

Early stopping from the base file (no stop before step 1000, then after 4 checks without a better validation loss) applied to all but Ukrainian and Romanian. Those two were started before it was added: Ukrainian ran all 2500 steps, and Romanian ended at step 1766.

| Language | Steps kept | Last step logged | Validation loss |
|---|---|---|---|
| pa | 750 | 1750 | 3.7885 |
| ta | 1000 | 2000 | 3.7180 |
| bn | 1000 | 2000 | 3.8754 |
| ur | 1000 | 2000 | 3.5482 |
| fa | 1000 | 2000 | 3.4692 |
| uk | 1500 | 2500 | 2.9721 |
| vi | 1500 | 2500 | 3.2581 |
| ro | 750 | 1766 | 3.0717 |

Steps kept and validation loss come from each adapter's `meta.json`, the last step from the run's `metrics.jsonl`. Git ignores both, so the values are kept in [`../training-runs.json`](../training-runs.json). Steps kept is also recorded in `results/eval/<lang>.json`.

`configs/train/<lang>.yaml` still inherits 3000 steps from the base file, because the scaling study works out its step budgets from it. To repeat a published run, use the file here.

## Precision comparison

Punjabi, fp32 against bf16, everything else equal:

| Files | Step limit |
|---|---|
| `_ab_pa_fp32.yaml`, `_ab_pa_bf16.yaml` | 3000, from the base file |
| `_ab2_pa_fp32.yaml`, `_ab2_pa_bf16.yaml` | 300 |

## Evaluations made with these adapters

`results/eval/` was made with the original stop rule, which ends speech when one sound repeats twice. Those summaries are older than the `repetition_stop` field, so they don't name the rule. `results/eval-repetition3/` compares that rule with gentler ones for Ukrainian and Tamil ([results](../stop-rule.md)), and its summaries record which one was used.
