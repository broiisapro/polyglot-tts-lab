# Scaling study

How much does more training speech help? Each language is trained on **1 h**,
**3 h** and **all the speech there is**, and the character error rate (CER) of
the three adapters is compared. All three are trained for this study, in the same
way. Seven languages use the FLEURS
train split, which holds 4.3 to 7.2 h of usable speech per language. Ukrainian
uses Common Voice and has no largest set
([why](#ukrainian-without-the-common-voice-archive)).

## Results

CER on the 100 test sentences, with the 95% interval in brackets; lower is
better. "Base" is the model before fine-tuning. The last column is the published
model, which isn't part of the curve ([why](#how-to-read-it)). A cell says "pending" until its
adapter has been scored with the stop rule and recogniser that all points share.

<!-- scaling:start -->
| Language | Base | 1 h | 3 h | Largest set | Published model (3 h) |
|---|---|---|---|---|---|
| pa | pending | pending | pending | pending | pending |
| ta | pending | pending | pending | pending | pending |
| bn | pending | pending | pending | pending | pending |
| ur | pending | pending | pending | pending | pending |
| fa | pending | pending | pending | pending | pending |
| uk | pending | pending | pending | pending | pending |
| vi | pending | pending | pending | pending | pending |
| ro | pending | pending | pending | pending | pending |
<!-- scaling:end -->

`ptl report --scaling` fills this table from `results/scaling/`. The steps and
the source file of every point are in
[results/REPORT.md](../results/REPORT.md) once there are points.

### How to read it

- **The interval covers the choice of sentences, nothing else.** Each point is
  one adapter, trained with one seed, and speaks each sentence once. A small step
  between two points can be chance.
- **The published models stand beside the curve.** They were trained on the same
  3 h, but on a Mac with 32-bit floats and at most 2500 steps. The study's models
  are trained on a Colab GPU with 16-bit floats (bf16) and the study's own step
  limits. In a short test on Punjabi, 16 bits gave a 2.28% higher validation loss
  ([training](training.md#why-32-bit-floats)). With the published models on the
  curve, that difference would look like an effect of the training hours. The main
  table and the downloads use the published models.
- **More hours also mean more steps.** The step limit grows with the hours: 1000
  for 1 h, 3000 for 3 h, up to 7250 for the largest set. The adapter with the
  lowest validation loss is kept; in the published runs that was between step 750
  and step 1500.
- **The largest set is a little smaller than its label.** The hours in the label
  include the validation clips, which aren't trained on: 0.09 to 0.15 h per
  language.
- **FLEURS is also the source of the test sentences**, for every language but
  Ukrainian. No test sentence is trained on, but the kind of speech is the same.

| | pa | ta | bn | ur | fa | uk | vi | ro |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Largest set, label (h) | 4.29 | 5.01 | 6.53 | 4.76 | 6.34 | none | 7.21 | 7.08 |
| Of which trained on (h) | 4.20 | 4.93 | 6.39 | 4.66 | 6.21 | none | 7.06 | 6.95 |

The rest of this page describes the result files, the runners and the notebook.
A point can be trained on the local machine or on Colab
(`ptl scale run --local`), or on a rented cloud GPU (`ptl cloud run`, which needs
an approved budget). The study doesn't use `ptl cloud run`.

## Scaling result files

Each extra budget writes `results/scaling/<lang>-<hours>h.json`, for example
`results/scaling/pa-1h.json` and `results/scaling/pa-4.28932h.json` for all the
speech there is. At 3 h there are two files, for two different models:

| File | Model |
| --- | --- |
| `results/scaling/<lang>-3h-study.json` | trained for the study; the curve's 3 h point |
| `results/scaling/<lang>-3h.json` | the published model, scored again on Colab with the recogniser of the other points |

The file is validated by `ScalingPoint` (`polyglot_tts.eval.scaling`):

| Field | Type | Meaning |
| --- | --- | --- |
| `schema_version` | int | currently `1` |
| `language` | str | target language code (`pa`, `ta`, `bn`, `ur`, `fa`, `uk`, `vi`, `ro`) |
| `train_hours` | float > 0 | training data budget in hours; must match the filename |
| `steps` | int ≥ 0 | the step training ended at; for the published model, the step that was kept |
| `provider` | str | `local` for `ptl scale run --local`, on Colab too; `modal` for `ptl cloud run` |
| `gpu` | str | the device (`cuda`, `mps`) or, for `ptl cloud run`, the GPU model |
| `cost_usd` | float ≥ 0 | cost of a `ptl cloud run`; `0` for all others, so Colab units are not counted |
| `variant` | `"study"`, or left out | `"study"` in the study's 3 h point only |
| `eval_summary` | `EvalSummary` | full evaluation summary of this budget's fine-tuned model (same schema as `results/eval/<lang>.json`) |

File-name validation is strict: the stem must be `<language>-<hours>h`, the
language and `train_hours` must equal the fields inside the file (the name
carries the hours to six significant digits), the embedded
`eval_summary.lang` must match, and the summary must contain an `ft` system.
Unknown extra fields are rejected, and so are duplicate points for the same
language and hours. The ending `-study` and the field `variant` must agree, so a
file that was renamed is refused. So is a `-3h-study` file that holds the same
adapter as `-3h`.

Without a `-3h` file the report takes the published model from
`results/eval/<lang>.json`, and refuses the table if its recogniser or stop rule
differs from the other points'.

## Report

`ptl report --scaling` (and `ptl report`, which includes the section
automatically whenever `results/scaling/*.json` files exist) adds a
`## CER vs training hours` section to `results/REPORT.md`:

- a table with one row per language and training budget: language, hours,
  fine-tuned CER, the training step whose adapter was kept, provider, GPU, cost
  in USD, and a relative link to the source JSON;
- a `### Curve` list per language, for example
  `- pa: 1 h 0.450 → 3 h 0.360 → 4.28932 h 0.320; published model 0.340`
  (made-up numbers);
- a `### Shorter curves` list with what a language's curve lacks and why: no
  larger set, as for Ukrainian, or no 3 h point yet. The published model never
  fills that gap;
- `report --scaling` refuses a language whose selected curve points use more
  than one ASR backend (for example an M5 `mlx` 3 h point mixed with Colab
  `faster-whisper-cuda` scaling points), or one backend with different settings;
- `report --scaling` also refuses a table whose points were made with different
  repetition-stop rules, whichever language they belong to, and names the files
  of each rule. Files from before the rule was recorded count as rule `2`. The
  section ends with the rule every point used;
- a `Scaling-point ASR:` line naming each embedded evaluation summary's ASR
  backend/model/revision, so local or CUDA backends are visible in the
  report (for example `faster-whisper-cuda` from Colab).

Languages without scaling files do not appear in the section, and when no
scaling files exist the section is omitted entirely. Rows are ordered by the
project language order and then ascending training hours. `ptl report --check`
covers the section and the results table at the top of this page: a scaling file
that was edited without running `ptl report --scaling` again fails the check.

## Nested training subsets and available hours

For the curve to compare like with like, each larger training budget must
contain the smaller budget's data. `ptl data prep-cv --train-hours <hours>`
builds that nested subset for a Common Voice language:

- **Same val set for every budget.** Whole val speakers are added in the
  seeded few-clips-first order from the cheap-filtered candidates, leaving at
  least one candidate for train, until the UTMOS-filtered val split holds the
  target `max(20, round(0.02 × candidates))` passing clips. The minimum is
  therefore applied after UTMOS (a speaker whose clips fail UTMOS is rejected
  and further whole speakers are added), and the val rows are identical no
  matter which `--train-hours` value is requested. Train never contains a val
  speaker.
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
  at the requested hours, so the train sets satisfy
  `train(3 h) ⊂ train(10 h) ⊂ train(20 h)` deterministically (same seed and
  salt give byte-identical manifests), and the per-speaker cap holds in every
  subset.
- When the archive does not hold enough clips to reach the requested hours,
  train takes every eligible clip and reports the actual `hours` (capped at
  what is available).

Explicit budgets write into their own directory, `data/processed/<lang>/h<hours>/`
(`train.jsonl`, `val.jsonl`, `wav/`), so several budgets never overwrite each
other. Without `--train-hours`, `ptl data prep-cv` applies the same nested
selection at the configured `train_hours` (3 h) and writes the default
`data/processed/<lang>/` files, which are therefore identical in content to the
nested `h3` subset (only the WAV directory prefix differs).

For the FLEURS-source languages (all but `uk`), FLEURS train holds only 4.3 to
7.2 h, so larger budgets are capped at the available hours.
`ptl data build --train-hours` also keeps budgets nested: the whole val split
is sampled once from the seeded candidate shuffle (2 % of candidates, minimum
20, leaving at least one clip) before the hours cut, and train is the duration
prefix of the remaining shuffled clips. Val is identical for every budget and
`train(k h)` is a subset of `train(k+1 h)`.
`ptl data build --train-hours <hours>` accepts a budget, never exceeds the
available filtered clips, writes the actual train/val manifests and WAVs in
`data/processed/<lang>/h<hours>/`, and prints `available_hours=<h>` on its
result line. Default builds stay in `data/processed/<lang>/` and use the same
nested selection at the configured 3 h budget, so they match the explicit `h3`
subset. The `available_hours.json` sidecar stays in `data/processed/<lang>/`.
`ptl data stats --available` reports
the maximum available training hours per language:

```
pa available_hours=4.2893 source=fleurs-train
uk available_hours=3.0617 source=manifests
```

The validation clips are included.

The sidecar is preferred; otherwise a FLEURS-source language can be scanned
from a FLEURS train parquet, and every language falls back to the total hours
of its built manifests (`source=manifests`).

## Local runner

`ptl scale run --lang <code> --hours <h> --local` trains one scaling budget on
the local machine (M5/MPS, CPU, or CUDA on Colab) without spend approval:

1. builds the nested budget manifests in
   `data/processed/<lang>/h<h>/` with the same nested-budget FLEURS or Common
   Voice builder (Common Voice languages such as `uk` take `--archive <dir>` or
   find an archive under `data/raw/`);
2. writes the scale config `configs/scale/<lang>-<h>h.yaml` using the local
   device policy;
3. precomputes into the per-budget cache `data/cache/<lang>/h<h>/`;
4. trains the adapter into `artifacts/adapters/scale/<lang>-<h>h/` (never
   overwriting a shipped `artifacts/adapters/<lang>/` adapter). When that
   adapter is already complete, it isn't trained again: it was trained on the
   same manifests, it is its run's best checkpoint, and the run's
   `metrics.jsonl` shows that it reached its last step or stopped early. So a
   run that failed while scoring carries on with the scoring. A run that was cut
   off while training goes on from its last checkpoint (one every 250 steps),
   provided that its settings, step limit and data are the same; they are noted
   in the run's `scale-run.json`. Early stopping then counts from zero again, so
   such a run can take up to three validations more;
5. evaluates base and fine-tuned systems and writes the summary under
   `artifacts/eval/scaling/`, then the `ScalingPoint` to
   `results/scaling/<lang>-<h>h.json` with `provider="local"`, the selected
   local device and `cost_usd=0.0`.

A 3 h budget writes `<lang>-3h-study` instead of `<lang>-3h`, for the adapter and
the point alike, because the plain name belongs to the published model. It uses
the default manifests in `data/processed/<lang>/` when they are complete: they
hold the same clips as `h3/`, and the published model was trained on them.

If a requested budget is capped at a language's available hours, the manifest
folder/config use the requested label while the result filename,
`train_hours` and scaled adapter directory use the effective hours, matching
the cloud path. Without `--local` the command refuses and points to the
approval-guarded cloud runner.

`ptl scale run --local` also accepts `--lock-dir <shared-dir> --session-id <id>`
for parallel runs: it takes a per-language exclusive lock under the shared
directory and refuses to start if another session holds the language, releasing
it after the run. The trainer's first 100 `step_s` values are summarised as
`measured_s_per_step_100=<s> s/step` as soon as they exist (and at the end as a
fallback) so GPU choices can be compared.

`--repetition-stop <rule>` sets the stop rule used for the evaluation (`2`, `3`,
`aligned80`, `3@aligned80`); without it the model config decides. A rule that
isn't valid is refused before training starts.

On a CUDA device (`--device cuda`, for example Google Colab) the runner selects
`configs/scale/model_cuda.json` (devices `["cuda", "cpu"]`), writes the scale
config with `device: cuda` and `dtype: bf16`, and evaluates with the
`faster-whisper-cuda` ASR backend so each embedded `EvalSummary.asr.backend`
records the CUDA evaluator and the report's scaling ASR line notes it. Local
M5 runs keep `fp32` and the local model policy.

## Scoring finished points again

Points can only be compared when they were made with one repetition-stop rule.
`ptl scale rescore` scores a language's finished adapters again, without
training:

```bash
uv run ptl scale rescore --lang pa --repetition-stop 3 --main-adapters <folder>
```

- It takes every adapter `artifacts/adapters/scale/<lang>-<hours>h/` whose
  training run has written a point file. The trainer saves its best adapter
  while it is still running, so an adapter without a point file is reported as
  `UNFINISHED` and left alone.
- `--main-adapters` names a folder with the unpacked main adapters and adds the
  published model's point.
- The new point replaces `results/scaling/<lang>-<hours>h.json` in one step. The
  old file is kept in `results/scaling-rule-<old rule>/`; steps, provider, GPU
  and cost are carried over from it.
- A point that already has this rule, recogniser (with its retry settings) and
  adapter is skipped. Clips
  are kept per rule in `artifacts/eval_audio/repetition-<rule>/` and are written
  in one step, so a run that was cut off continues with the next clip.
- `--lock-dir` and `--session-id` work as for `ptl scale run`, but the locks are
  in `<lock-dir>/rescore/`: scoring never blocks a session that is training.

`ptl scale record-point` also keeps the file it replaces when the rule differs.

## Google Colab runner and data export

`notebooks/colab_runner.ipynb` runs the confirm check and the scaling curve on
a CUDA Colab runtime straight from the public repository. **L4** is the
recommended GPU for this workload (the probe accepts any CUDA runtime and
prints the device name). It is safe for several sessions running in parallel
against one Google Drive:

- clones the commit named in the `PINNED_COMMIT` cell parameter (it stays on the
  speech code that spoke the study's other points; the newer decoder on `main`
  hasn't been compared with it on an NVIDIA GPU), installs with
  `uv sync --frozen` (the locked Linux torch wheel includes CUDA and its NVIDIA
  dependencies), checks `torch.cuda.is_available()` and names the device;
- mounts Google Drive and keeps `data/`, `artifacts/` (runs, checkpoints,
  adapters and eval audio), `results/`, `assets/` and `logs/` under
  `MyDrive/polyglot-tts-lab/`. `SESSION_ID` gives each parallel session its own
  local clone path, repository temp directory, `logs/<session>/` directory and
  `downloads/polyglot-tts-lab-results-<session>.zip`;
- **one shared tokenizer for all sessions and languages.** Upload the Mac's
  `assets/tokenizer/` once to `MyDrive/polyglot-tts-lab/assets/tokenizer/`
  (or upload `main-adapters.zip` containing it). Every session runs
  `ptl scale prepare-tokenizer --out <shared-dir> --expected-sha256 <hex>`;
  the directory is written once atomically from the source when absent and
  never overwritten, and any hash mismatch refuses to continue. Sessions never
  run `ptl model extend-tokenizer`;
- keeps the clone's own `data/`, `results/` and `assets/` folders on the Colab
  machine and links Drive's in their place, so any number of new sessions can
  use one Drive;
- requires `REPETITION_STOP` in the first cell for every mode that scores, and
  stops before doing anything when it isn't set;
- fetches FLEURS eval subsets (and builds FLEURS train manifests for requested
  non-`uk` languages) from the Hub, skipping data that is already complete (see
  below); unpacks the files of the `uk` bundle that
  aren't on Drive yet when `uk` is trained;
- `MODE = "confirm"` (optional; uk was confirmed on the M5) trains one
  language with the main config on `--device cuda` and evaluates `gt,base,ft`
  with `--asr faster-whisper-cuda`, printing `short_outputs`, the `forcing EOS
  token` warning count as `forced_eos` and gt/base/ft CER;
- `MODE = "scaling"` runs `ptl scale run --lang <code> --hours <h> --local
  --device cuda --session-id <id> --lock-dir <shared-locks>` for the 1 h and
  maximum-available-hours (capped 20 h) points of each requested language.
  The shared lock refuses a language another session is already running, and
  the session prints the `measured_s_per_step_100` timing after the first 100
  training steps;
- `MODE = "scaling3h"` does the same for the study's own 3 h point of all eight
  languages, whatever `LANGUAGES` says. It first prints how many points are left
  with an estimate: `EXPECTED scaling3h: 8 points, about 10.0 h and 17 units`. It
  needs `uk-data.zip`. Finished languages are skipped, and a training that was cut
  off goes on from its last checkpoint. The published adapters aren't read or
  changed;
- `MODE = "full"` and `MODE = "seeds"` score the 8 main adapters on every test
  sentence, or on 100 sentences with three seeds (see below);
- when a point or a language fails, `scaling`, `scaling3h`, `rescore`, `full` and `seeds` go
  on with the next one. The zip is still written, and the last cell names what
  isn't finished and why. Running all cells again does only that;
- `MODE = "rescore"` runs `ptl scale rescore` for all eight languages with the
  main adapters from `main-adapters.zip`. After a disconnect run all cells
  again. A language that another session is scoring counts as not finished;
- `MODE = "main3h"` extracts `MyDrive/polyglot-tts-lab/main-adapters.zip`
  (the 8 main adapters plus tokenizer packed after the M5 run), evaluates each
  adapter with `gt,base,ft` on the same `faster-whisper-cuda` backend and
  writes `ptl scale record-point --hours 3` as
  `results/scaling/<lang>-3h.json`. The report shows those files beside the
  curve, scored with the same recogniser; it refuses a language whose files mix
  recognisers;
- `MODE = "collect"` writes one combined
  `downloads/polyglot-tts-lab-results-all.zip`; normal modes write one
  `downloads/polyglot-tts-lab-results-<SESSION_ID>.zip` containing that
  session's result JSON, logs, `metrics.jsonl` (and optionally its adapters).
  Temporary zip files are session-specific, so parallel sessions never collide.

### Full test sets and the seed check

| | `MODE = "full"` | `MODE = "seeds"` |
| --- | --- | --- |
| Sentences | every FLEURS test recording | the 100 of the main evaluation |
| Systems | `gt`, `base`, `ft` | `base`, `ft` with three seeds each |
| Results | `results/eval_full/<lang>.json` | `results/eval_seeds/<lang>.json` |

In the first cell set `MODE`, `REPETITION_STOP` and a `SESSION_ID`, and run all
cells. Both need `main-adapters.zip` on Drive. `ptl scale study-plan` first
prints, for every language, the clips and scores that are left, and then
`EXPECTED full: about <h> h and <n> units`. The time per clip is the median gap
between the clips that earlier sessions left on Drive; without enough of those
it is a guess, and the line says so. The time to score a clip is always a guess.
`UNITS_PER_HOUR` is the rate used for the units: 1.7 is what others measured
for an L4 in 2026, not a price from Google. To stop after reading the estimate,
interrupt the cell. Keep the same `SESSION_ID` after a disconnect: the lost
session's lock on its language only opens for that name, or after a day.

`ptl scale study` then scores one language after another. After a disconnect
run all cells again:

- a language whose summary has this rule, recogniser, adapter and number of
  sentences is skipped;
- in the middle of a language, clips that exist are not made again, and scores
  are kept clip by clip in `<lang>.partial.jsonl` until the language is done.

The zip also holds the sentences of the full sets. After unpacking it on the
machine with the training manifests, `ptl data leakage-check` shows that no test
sentence was trained on.

The check says how many clips and test sentences it compared. It fails when there
is no training data, or no test sentences for a language that has training data.
`ptl data build` also stops when it has no test sentences to leave out.

### Data that is already prepared

`ptl data fetch-fleurs --skip-complete` and `ptl data build --skip-complete` do
nothing when the data is complete: its manifests are the ones this version of
the code writes, and every clip they name is there in full. A successful run
leaves a small stamp (`prepared.json`) with the settings and the manifests'
checksum. Data from before the stamps is recognised by the checksums in
`src/polyglot_tts/data/prepared.py`. After a change to what the builders write,
raise `RECIPE_VERSION` there; a test fails when that is forgotten.

Create the `uk` data bundle on the Mac with:

```bash
uv run ptl scale export-data --lang uk --out ~/Desktop/uk-data.zip
```

`ptl scale export-data --lang uk --out <zip>` packs every
`data/processed/uk/**/*.jsonl` manifest (the 3 h set and every budget folder
such as `h1/`), sidecar files and every audio file those manifests reference,
using repo-relative archive paths (`data/processed/uk/...`).

### Ukrainian without the Common Voice archive

Ukrainian trains from Common Voice, whose archive has to be downloaded by hand.
Without it, a smaller set can be taken from the 3 h set that is already built:

```bash
uv run ptl data nest --lang uk --train-hours 1
uv run ptl scale export-data --lang uk --out ~/Desktop/uk-data.zip
```

`ptl data nest` follows the rule of the other languages: a fixed seeded order,
the same validation split, and clips in that order until the hours are reached.
Every set is therefore part of the larger ones. A speaker keeps to
`max_speaker_share` of the smaller set, clips that share a sentence with the
validation split are left out, and a set that holds a test sentence is refused.
The manifests name the audio of the 3 h set, so nothing is stored twice.

The largest set does need the archive. Until it is there Ukrainian has two
points, 1 h and 3 h; the notebook says so, and the report lists the
language under "Shorter curves" with the reason. With the archive:

```bash
uv run ptl data prep-cv --lang uk --archive <cv-dir> --train-hours <max-hours>
```

`ptl scale run --local` reuses those prebuilt `data/processed/uk/h<h>/` manifests
when no archive is present on Colab, and the notebook trains every budget
in the bundle except 3 h, which has a mode of its own (`scaling3h`). The seven FLEURS
languages run their scaling points from Hub data.

## Cloud-GPU runner

Budgets can also run on a rented cloud GPU (Modal), with spend approval
required. The study doesn't use it. The runner lives in
`src/polyglot_tts/cloud/` and is only ever active with an explicit
budget approval; local training defaults remain MPS/CPU.

### Measuring and planning

`configs/scale/throughput.json` holds the throughput assumptions used for
planning and step budgets:

```json
{"schema_version": 1, "provider": "modal", "gpu": "A100 40GB", "steps_per_s": 0.55, "tokens_per_step": 34500, "precompute_hours": 0.25, "eval_hours": 0.25}
```

`steps_per_s` is the measured cloud-GPU training speed (update it from the
calibration run), `tokens_per_step` is the mean token count of one optimizer
step, and `precompute_hours` / `eval_hours` are the per-budget non-training
GPU overheads for precompute and evaluation. `--gpu-usd-per-hour` must be
strictly positive. `ptl cloud plan --langs <codes> --hours 10,20 --gpu-usd-per-hour X`
prints, per language and budget:

- `steps` from the scale config formula: baseline `max_steps × hours ÷
  configured train_hours`, rounded to the nearest 250 steps (minimum 250);
- `training_gpu_hours = steps ÷ steps_per_s ÷ 3600`;
- `gpu_hours = training_gpu_hours + precompute_hours + eval_hours`;
- `cost_usd = gpu_hours × gpu-usd-per-hour`;
- `tokens = steps × tokens_per_step`;

followed by a `TOTAL` line. Languages are capped at their maximum available
hours (capped at 20 h for the curve; Ukrainian from Common Voice manifests, the
rest from FLEURS `available_hours.json` sidecars/manifests). Requested budgets
for the same language that cap to the same effective hours (for example 10 h
and 20 h when only 7.5 h are available) are rejected instead of producing
duplicate curve points, and capped hours are noted in the output.

### Scale configs

`configs/scale/<lang>-<hours>h.yaml` is a regular train config that extends
`configs/train/_base.yaml` and raises the budget for a cloud run:

```yaml
extends: ../train/_base.yaml
lang: uk
train_hours: 10.0
max_steps: 10000
device: cuda
dtype: bf16
```

`ptl cloud run` (re)generates the requested config from the baseline
`configs/languages/<lang>.yaml` and `configs/train/<lang>.yaml`; the committed
configs cover 10 h and 20 h for all eight languages. `device: cuda` is only
valid in the device policy through the cloud model config
(`configs/scale/model_cuda.json`, devices `["cuda", "cpu"]`); the local
`configs/model.yaml` and train configs keep `mps`/`cpu`.

### Spend guard and approval

`ptl cloud run --lang <code> --hours <hours> --gpu-usd-per-hour <X>` refuses to
spend money unless **both** conditions hold:

1. `--confirm-spend` is passed;
2. the approvals file named by the `PTL_APPROVALS_FILE` environment variable
   (missing or empty variable means no approval; `--approvals` can override the
   path) contains a line `APPROVED cloud-spend <max USD>` whose amount covers
   **cumulative** spend:
   already-spent USD from the gitignored JSON spend ledger
   (`--spend-ledger`, default repo-root `artifacts/cloud/spend_ledger.json`) plus the
   estimated cost for this run must not exceed the approved maximum.

The guard runs before any Modal call; refusals exit with code 1 and write
nothing. For a real (non-dry-run) run, a reservation entry priced at
`timeout × gpu-usd-per-hour` is written to the ledger under a file lock before
Modal is called and reconciled in `finally`: a successful run settles the entry
to `min(reserved, elapsed hours × gpu-usd-per-hour)` using the wall-clock time
of the `.remote()` call, while a failed or timed-out run leaves the reservation
in place so it still counts against the approved budget. If Modal raises a
`modal.exception.Error` before any remote call starts (for example while
building or entering the app), the failing entry is marked failed with cost 0
so the reservation is released. Concurrent runs see
each other's reservations under the lock and cannot reserve past the approved
total. The Modal function timeout is
`min(remaining budget, 1.25 × estimate) ÷ gpu-usd-per-hour` (in seconds, capped
at 12 h) and passed via `run_scaling_job.with_options`. Costs, the estimated
budget inputs and ledger entries must be finite and non-negative.
`--dry-run` runs the plan and guard, generates the scale config and prints the
upload/download lists, timeout and cost without contacting Modal or touching
the ledger.

### Run flow

When `--hours` is capped at a language's available training hours, the job
keeps the requested budget label for the built data folder and config/job file
names (`data/processed/<lang>/h<requested>/`,
`configs/scale/<lang>-<requested>h.yaml`, `job-<lang>-<requested>h.json`), while
the scaling result and its `ScalingPoint.train_hours` use the effective training
hours (`results/scaling/<lang>-<effective>h.json`, e.g. a 10 h request capped at
7.5 available hours writes `pa-7.5h.json` with `train_hours = 7.5`) and the
planned steps and cost stay capped. Before any spend reservation or Modal call, `ptl cloud run` checks
locally that every upload path exists and exits 1 listing missing paths without
touching the ledger.

Before any paid run (and after any image change), smoke-check that the image's
executing Python can import the installed project and dependencies with one
command:

```bash
uv run --extra cloud modal shell src/polyglot_tts/cloud/modal_app.py::run_scaling_job \
  -c 'python -c "import polyglot_tts, yaml, pydantic; print(\"MODAL IMAGE OK\")"'
```

It must print `MODAL IMAGE OK` before any paid run. The image exports the locked runtime
requirements (`uv export --frozen --no-dev --no-hashes`) and installs them with
the project into the system interpreter
(`uv pip install --system -r /tmp/requirements.txt /app`) rather than an
isolated `.venv` that Modal's function interpreter does not use.

`ptl cloud run` builds a job payload (validated by tests) and calls the Modal
app in `src/polyglot_tts/cloud/modal_app.py` (`App("polyglot-tts-scale")`,
GPU `A100-40GB`); each job's nested remote function is decorated with
`serialized=True` so Modal accepts it. The Modal image bakes in the project directory with
`Image.add_local_dir(..., remote_path="/app")` (covering every path in the
job's upload list: one language's budget manifests
`data/processed/<lang>/h<hours>/{train,val}.jsonl`, every audio file those
manifests reference, the per-budget precompute cache
`data/cache/<lang>/h<hours>`, tokenizer assets, the scale config, the CUDA-permitting
model config, eval items/audio, and the source tree/lockfile), installs the
project and its locked runtime requirements from the exported requirements file
inside the image, and mounts a `modal.Volume` at `/app/vol` for
data/outputs persistence. Inside the GPU
container it runs three commands in order:

1. `ptl train precompute --lang <lang> --device cuda --model-config <cloud model config> ...`;
2. `ptl train --config configs/scale/<lang>-<hours>h.yaml --device cuda
   --model-config <cloud model config> ...`
   (trains on CUDA with the raised `train_hours`/`max_steps`);
3. `ptl eval --lang <lang> --engine chatterbox --asr faster-whisper
   --model-config <cloud model config> ...`.

The remote function returns the adapter files (base64 in the outcome) plus
the evaluation summary; the local CLI materialises every path in the job's
download list — `artifacts/adapters/scale/<lang>-<hours>h/` and
`results/scaling/<lang>-<hours>h.json` (`ScalingPoint` schema above, with the
provider, GPU, reconciled cost and embedded evaluation summary), which the
report picks up as described in the report section. The scaled adapter path
uses the effective hours and never overwrites the shipped
`artifacts/adapters/<lang>/` adapter; eval inside the container receives that
scaled adapter through `--adapter`.
