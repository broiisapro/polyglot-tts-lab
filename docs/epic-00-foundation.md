# Epic 00 — Foundation

## Goal

Epic 00 turns an empty repository into a buildable Python 3.12 project with a locked
toolchain, the frozen shared contracts every later workstream depends on, a CLI whose
sub-apps are pre-created stubs, the model/language/training configs, bundled
fixtures and CI on the self-hosted macOS runners. After it, five workstreams (data,
model + training, evaluation, serving, site + MOS) build in parallel without
touching each other's files or the lockfile.

## How it works

### Package layout

- `pyproject.toml` defines project `polyglot-tts-lab`, package `polyglot_tts` under
  `src/`, `requires-python = ">=3.12,<3.13"`, and the console script
  `ptl = "polyglot_tts.cli:app"`. Runtime dependencies cover all of Phase 1, plus
  extras `mlx` (darwin-only MLX Whisper) and `mdc` (Mozilla Data Collective SDK) and
  a `dev` dependency group. Ruff, mypy and pytest configuration (`testpaths`,
  `asyncio_mode = "auto"`, markers `model` and `slow`) live in the same file.
- `uv.lock` is committed and resolves 178 packages; `uv sync --frozen --extra mlx`
  produces a working environment on the Apple M5 (torch 2.6.0, transformers 5.2.0,
  peft 0.21.2, `torch.backends.mps.is_available()` is `True`).
- `src/polyglot_tts/` holds `types.py`, `errors.py`, `schemas.py`, `config.py`,
  `audio.py`, `fakes.py`, `cli.py`, `cli_common.py`, and the subpackages `data`,
  `model`, `train`, `eval`, `serve`, `site`, `mos`, `text`, each with an
  `__init__.py` and (where the CLI needs one) a `cli.py`.
- `tests/` mirrors the package layout; every directory is a package with
  `__init__.py`, so same-named test modules cannot collide across workstreams.

### Frozen contracts

- `polyglot_tts.types`: `System`, `Audio`, `SynthRequest`, `SynthResult`, and the
  `Synthesizer` / `StreamingSynthesizer` protocols. mypy strict applies.
- `polyglot_tts.errors`: `PolyglotTTSError`, `UnknownVoiceError`,
  `UnsupportedLanguageError`, `TextTooLongError`, `SampleRateError`.
- `polyglot_tts.schemas`: `ManifestRow`, `EvalItem`, `EvalSummary` (with
  `AsrInfo`, `SystemMetrics`, `AdapterInfo`, `BaseModelInfo`), `BenchReport` (with
  `BenchLevel`, `Percentiles`), `MosKit`, `MosKitItem`, `MosKey`, `MosRatings`,
  `MosResult` (with `MosSystemResult`). All models forbid unknown keys.
- `polyglot_tts.config`: `LANGUAGES`, `ModelConfig`, `LanguageConfig`, `TrainConfig`,
  `EvalConfig`, `SiteConfig` and their loaders.
- `polyglot_tts.text.normalize.normalize_for_eval`.
- `polyglot_tts.audio`: `resample`, `load_audio`, `save_wav`, `save_mp3`.

Exact signatures appear under "Interfaces for future epics".

### CLI stub pattern

`src/polyglot_tts/cli.py` defines the Typer root and mounts one sub-app per
workstream: `data`, `model`, `train`, `eval`, `serve`, `site`, `mos`, each imported
from that package's own `cli.py`. Top-level `doctor`, `smoke`, `report`, `say` and
`bench` delegate to plain functions in the owning packages (`model.cli.doctor`,
`train.cli.smoke`, `eval.cli.report`, `serve.cli.say`, `serve.cli.bench`). Every
command is a stub that prints `not implemented` and exits 2; `ptl --help` lists the
full tree. Workstreams implement their own `cli.py` bodies and never edit the root.

### Configs

- `configs/model.yaml` pins `ResembleAI/chatterbox` at
  `5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18`, lists the five files upstream
  `from_local(t3_model="v3")` reads (`ve.pt`, `t3_mtl23ls_v3.safetensors`,
  `s3gen.pt`, `grapheme_mtl_merged_expanded_v1.json`, `conds.pt`), the device
  policy (`mps` then `cpu`) and `dtype: fp32`.
- `configs/languages/<code>.yaml` (8 files) carry the language table (name, script,
  FLEURS config, Common Voice locale, Whisper code, proxy language), the training
  source (`fleurs` for pa, ta, bn, ur, fa; `cv` for uk, vi, ro), `train_hours: 3.0`,
  the Common Voice filter defaults (up-votes ≥ 2, no down-votes, 2–12 s, 10–200
  characters, no digits, UTMOS ≥ 2.5, 10 % per-speaker cap) and the warm-start
  strategy (`unicode_offset` for pa, ta, bn; `table` for ur, fa, uk, vi, ro).
- `configs/train/_base.yaml` holds the LoRA recipe (r 32, alpha 64, dropout 0.05,
  q/k/v/o projections), optimiser settings, step/checkpoint/eval cadence, loss
  weights and device policy; `configs/train/<code>.yaml` (8 files) extend it and set
  `lang`.

### CI jobs

- `.github/workflows/ci.yml`: jobs `lint` (ruff check, ruff format --check, mypy) and
  `test` (`uv sync --frozen --extra mlx`, then
  `uv run pytest -m "not model and not slow" -q` with `HF_HUB_OFFLINE=1`), both on
  `runs-on: [self-hosted, macOS, ARM64]`, with a `concurrency` group that cancels
  superseded runs. uv is installed from the pinned `astral-sh/setup-uv` release.
- `.github/workflows/attribution.yml`: job `attribution` checks the PR title, body
  and every commit message, author and committer name/email in `base..head` against
  the repository Actions variable `ATTRIBUTION_PATTERN`, case-insensitively, and
  fails closed when the variable is empty. The check script contains no tool or
  product names and receives all pull-request text through `env:` only.
- Required status checks on `main` are not enabled yet; green runs are confirmed by
  hand until the workflows have reported on merged pull requests.

### Fixtures

`tests/fixtures/` is committed and self-contained: no network access and no model
weights are needed by the default test run.

- `fleurs_mini/pa/`: 24 FLEURS Punjabi train clips (2–6 s, 16 kHz mono PCM_16);
  `train.jsonl` (16 `ManifestRow`s, `source: fleurs-train`), `val.jsonl` (4) and
  `eval.jsonl` (4 `EvalItem`s), with train/val/eval sentences mutually disjoint.
  Every `text` is NFC and every `text_norm` equals `normalize_for_eval(text, lang)`.
- `fleurs_mini/vi/`: 8 Vietnamese clips, `eval.jsonl`, and `nfd_pairs.json` listing
  each sentence in NFC and NFD form for the normalisation regression test.
- `recorded_asr/fleurs_mini_pa.json` and `recorded_asr/fleurs_mini_vi.json`:
  `gt/<utt_id>` transcripts produced by
  `mlx-community/whisper-large-v3-mlx` with the language forced, regenerated by the
  committed script `tests/fixtures/make_recorded_asr.py`. `recorded_asr/fake.json`
  holds synthetic `base/<utt_id>` (truncated) and `ft/<utt_id>` (close to
  reference) entries for the pa eval items, so evaluation tests can assert metric
  movement.
- `mos/`: kit id `fixture` (lang `pa`) with 6 items, two per system, in
  `kit/kit.json`; the private mapping in `kit/key.json`; five rater files
  `ratings_r1.json` … `ratings_r5.json`, exactly one of which fails an exclusion
  rule, so aggregation reports `MOS OK langs=1 raters=4 excluded=1`.
- `synth.py`: deterministic `sine`, `sweep` and `noise` generators returning
  `polyglot_tts.types.Audio` at any duration and sample rate (noise takes a seed).
- `ATTRIBUTION.txt`: FLEURS citation, CC-BY-4.0, dataset URL and revision, and every
  included FLEURS record id.
- `tests/test_fixtures.py` checks counts, rates, subtypes, durations, schema
  validity, NFC/text_norm agreement, the MOS exclusion arithmetic and attribution
  coverage, and bounds total fixture size to guard against accidental growth.

## Key decisions and reasoning

- **Every Phase 1 dependency at once.** The lockfile was created once in this epic so
  workstream branches never touch it and later dependency changes ship as single
  dedicated PRs (see Corrections). `uv lock` resolved the full set on the first attempt
  and the vendoring contingency was not needed.
- **`extra="forbid"` everywhere.** Config and schema models reject unknown keys, so a
  typo in a YAML file or a drifted JSON artefact fails loudly.
- **Nested models for JSON sub-objects.** The spec provided JSON examples; modelling
  them as pydantic classes (`AsrInfo`, `SystemMetrics`, `AdapterInfo`,
  `BaseModelInfo`, `BenchLevel`, `Percentiles`, `MosKeyEntry`, `MosSystemResult`)
  turns field-name drift into a validation error. `MosKey` is the bare
  `item_id → {system, utt_id}` mapping the spec describes.
- **MP3 output is constant bitrate.** libsndfile defaults to variable bitrate, where
  the requested `kbps` is reinterpreted as a quality level. `save_mp3` therefore sets
  `bitrate_mode="CONSTANT"` and maps `kbps` with libsndfile's own per-sample-rate
  formula; measured output for 2 s of 24 kHz audio at 64 kbps is ~16.7 kB.
- **The normaliser strips punctuation without inserting spaces** and applies the same
  function to reference and hypothesis, so CER is sensitive only to real content
  differences. NFC first makes precomposed and decomposed Vietnamese identical (the
  named regression test), and intra-word apostrophes and ZWNJ survive.
- **One exit-2 helper.** Stubs end through `cli_common.not_implemented()`, and the
  delegation targets are fixed now, so the root CLI never changes while workstreams
  fill in behaviour.
- **Groups with callbacks.** `train`, `eval` and `serve` use
  `invoke_without_command=True` callbacks, so `ptl train --config …`,
  `ptl eval --lang …` and `ptl serve --host …` work today and can gain subcommands
  later.
- **Fixtures are network-free and licence-clean.** Only FLEURS (CC-BY-4.0) audio is
  redistributed, with attribution; recorded transcripts come from an optional
  regeneration script so CI never downloads Whisper. The fake set lets evaluation
  tests assert improvements without any model.
- **The spike is documented, not repeated.** Load time, tokenizer reshape, LoRA
  trainable counts, step rate, memory, bf16 stability, CPU fallbacks and the
  upstream `T3.loss` transpose bug are recorded in `docs/architecture.md`; the
  training workstream builds against those facts.

## Interfaces for future epics

### `polyglot_tts.types` (mypy strict)

```python
System = Literal["gt", "base", "ft"]
FloatArray = np.ndarray[Any, np.dtype[np.float32]]


@dataclass(frozen=True)
class Audio:
    samples: FloatArray  # float32, mono, [-1, 1]
    sample_rate: int

    @property
    def duration_s(self) -> float: ...


@dataclass(frozen=True)
class SynthRequest:
    text: str
    language: str
    voice_id: str = "default"
    system: Literal["base", "ft"] = "ft"
    seed: int = 1337
    temperature: float = 0.8
    cfg_weight: float = 0.5


@dataclass(frozen=True)
class SynthResult:
    audio: Audio
    n_speech_tokens: int
    compute_s: float


class Synthesizer(Protocol):
    sample_rate: int

    def languages(self) -> list[str]: ...
    def voices(self) -> list[str]: ...
    def synthesize(self, req: SynthRequest) -> SynthResult: ...


class StreamingSynthesizer(Synthesizer, Protocol):
    def stream(
        self, req: SynthRequest, first_chunk_tokens: int = 25, chunk_tokens: int = 50
    ) -> Iterator[FloatArray]: ...
```

### Other import paths

- `from polyglot_tts.errors import PolyglotTTSError, UnknownVoiceError, UnsupportedLanguageError, TextTooLongError, SampleRateError`
- `from polyglot_tts.schemas import ManifestRow, EvalItem, EvalSummary, BenchReport, MosKit, MosKitItem, MosKey, MosRatings, MosResult`
- `from polyglot_tts.config import LANGUAGES, ModelConfig, LanguageConfig, TrainConfig, EvalConfig, SiteConfig`
- `from polyglot_tts.config import load_model_config, load_language_config, load_language_configs, load_train_config, load_eval_config, load_site_config`
- `from polyglot_tts.text.normalize import normalize_for_eval`
- `from polyglot_tts.audio import resample, load_audio, save_wav, save_mp3`
- `from polyglot_tts.fakes import FakeSynthesizer`

All loaders take `str | Path`; `load_language_configs(directory)` requires the
directory to contain exactly `LANGUAGES` and matches file stems to codes;
`load_train_config` resolves one `extends: _base.yaml` level by deep merge.

### `FakeSynthesizer`

`FakeSynthesizer(record: bool = False, token_delay_s: float = 0.0)` implements
`StreamingSynthesizer`. It reports 24 kHz, `LANGUAGES` and voices `["default"]`;
`UnknownVoiceError` and `UnsupportedLanguageError` guard the request; audio is a
pure tone whose frequency comes from a SHA-256 of
text/language/system/voice/seed and whose duration is proportional to the text
length at 25 tokens per second (`SAMPLES_PER_TOKEN = 960`). `stream()` yields
`first_chunk_tokens` and then `chunk_tokens` token-sized chunks whose concatenation
is bit-identical to `synthesize()`; `record=True` appends every `SynthRequest` to
`.requests`; `token_delay_s` sleeps per token to simulate compute in serving tests.

### CLI registration rule

A workstream adds commands inside its own `src/polyglot_tts/<pkg>/cli.py`, using the
module-level `app = typer.Typer(...)` already mounted in the root. The root also
delegates top-level commands through these fixed functions:

- `model.cli.doctor()`
- `train.cli.smoke()`
- `eval.cli.report(check: bool, gate: bool)`
- `serve.cli.say(text, lang, voice, system, out, stream: bool)`
- `serve.cli.bench(concurrency: str, requests: int, out: Path)`

The root `cli.py` is closed to edits; changing a delegation target needs its own
small PR.

### Fixture locations and formats

- `tests/fixtures/fleurs_mini/pa/{train,val}.jsonl` — `ManifestRow` lines with
  `source: "fleurs-train"`, `split` set, NFC `text` and `text_norm`; `audio_path` is
  relative to the repo root. `tests/fixtures/fleurs_mini/{pa,vi}/eval.jsonl` —
  `EvalItem` lines.
- `tests/fixtures/recorded_asr/<set>.json` — recorded-ASR fixture format:
  `{"backend": "recorded", "model": "<id or 'synthetic'>", "language_forced": true,
  "entries": {"<system>/<utt_id>": {"language": "<whisper code>", "text": "…"}}}`.
  The `recorded` backend reads `system/utt_id` keys and must receive a forced
  language.
- `tests/fixtures/mos/kit/kit.json` — `MosKit`; `kit/key.json` — `MosKey`;
  `tests/fixtures/mos/ratings_r*.json` — `MosRatings`. Aggregating them (excluding
  one rater) must print `MOS OK langs=1 raters=4 excluded=1`.
- `tests/fixtures/synth.py` — `sine(frequency_hz, duration_s, sample_rate=16000,
  amplitude=0.5, phase=0.0)`, `sweep(start_hz, end_hz, duration_s,
  sample_rate=16000, amplitude=0.5)`, `noise(duration_s, sample_rate=16000,
  seed=1337, amplitude=0.5)` and `silence(duration_s, sample_rate=16000)`; all
  return `Audio`.
- `tests/fixtures/ATTRIBUTION.txt` and `tests/fixtures/make_recorded_asr.py`
  (regeneration only; not part of the default run).

## Deviations from the plan

- `FloatArray` is an added alias in `types.py` (strict mypy requires type arguments
  on `np.ndarray`). No field or default differs from the specified contract.
- `EvalSummary.adapter` is required, matching the spec example: every Phase 1
  evaluation accompanies a trained language adapter.
- `EvalConfig` embeds the kickoff pinned revisions and the UTMOS hub tag as defaults,
  so evaluation is reproducible without restating them.
- Common Voice filters are grouped under `filters:` and the warm start under
  `warmstart:` (the spec text did not fix key names).
- The Vietnamese warm-start table is complete (all precomposed diacritic letters,
  including uppercase, mapped to base ASCII) rather than a minimal list; `fa` carries
  the three applicable mappings from the agreed set.
- Ruff's `flake8-bugbear` is configured with `extend-immutable-calls` for
  `typer.Argument`/`typer.Option`, the documented Typer setting.
- MP3 output is explicitly constant bitrate (see decisions).
- The pa fixture audio measures 3.22 MB, above the 3 MB target written in the
  fixtures issue, because FLEURS pa_in has only 61 unique sentences with a 2–6 s
  train clip and the train/val/eval sentences must be disjoint. Trimming audio or
  dropping clips was rejected; the bound in `tests/test_fixtures.py` is 3.3 MB and
  guards against accidental growth instead.
- `recorded_asr/fake.json` carries `"model": "synthetic"` as the fixture format
  permits, since its transcripts are constructed, not recorded.

## Corrections

Found in the foundation audit and fixed before parallel work started; shipped as issues
#13 and #14.

- **Lockfile (#13).** `pyarrow` is constrained to `>=24,<26` (pyarrow 26 refuses the
  pinned NumPy 1.26.4) and `setuptools` to `<81` (`resemble-perth` imports
  `pkg_resources`; without the pin `perth.PerthImplicitWatermarker` is silently `None`
  and outputs would reach the wire unwatermarked). `uv.lock` moved `pyarrow` 26.0.0 →
  25.0.1 and `setuptools` 84.0.0 → 80.10.2; no other package changed.
  `tests/test_dependencies.py` guards both.
- **Chatterbox V3 file list.** The five files `configs/model.yaml` names are the ones
  upstream `from_local(t3_model="v3")` actually reads: `ve.pt`,
  `t3_mtl23ls_v3.safetensors`, `s3gen.pt`, `grapheme_mtl_merged_expanded_v1.json`,
  `conds.pt`. The earlier `s3gen_v3.safetensors` / `ve.safetensors` pair was wrong;
  `chatterbox-tts==0.1.7` has no `t3_model` argument (it hard-codes V2), so the
  project's loader replicates upstream `from_local` for V3 from the pinned snapshot.
- **Chip.** The build machine reports itself as Apple M5 (10-core GPU) with 32 GB of
  unified memory: `sysctl -n machdep.cpu.brand_string` prints `Apple M5`, and
  `system_profiler SPDisplaysDataType` reports `Chipset Model: Apple M5` with
  `Total Number of Cores: 10` (GPU). The earlier wording named a higher chip variant;
  the machine's own report is authoritative. Chip strings are never hard-coded:
  `ptl doctor` and `/healthz` report the value read at runtime.
- **FLEURS speaker ids.** FLEURS ships no speaker ids, so each FLEURS clip is its own
  speaker, with `speaker_id = sha256(salt + utt_id)[:16]` (the fixture manifests use
  the salt `polyglot-tts-lab/fleurs/v1`) instead of gender placeholders. Conditioning
  prompts for FLEURS-source training come from the same clip, and the speaker-disjoint
  val split and per-speaker cap apply only to Common Voice languages; FLEURS speakers
  may overlap across splits, which the report notes.
- **Spike wording.** The spike numbers are lower bounds from a single run on a loaded
  machine. The throughput re-measure on an idle machine sets the final step budget
  (cap 4,000), and the fp32-vs-bf16 comparison is not yet finalised;
  `docs/architecture.md` §5 states both.

## Known limitations and deferred items

- Required status checks on `main` are added only after the CI workflow has reported
  on merged pull requests; until then green runs are confirmed by hand.
- `-m model` and `-m slow` tests never run in CI; CI runs with `HF_HUB_OFFLINE=1`
  and downloads no weights.
- All CLI commands are stubs that print `not implemented` and exit 2. Model loading,
  tokenizer extension, warm start, training, evaluation, serving, the site and MOS
  aggregation are later epics' work.
- `configs/train/_base.yaml` carries placeholder training values; `max_steps: 3000`
  is close to the spike's provisional 2,925 steps at batch 8 (see
  `docs/architecture.md`). The integration epic sets the final value.
- `configs/eval.yaml` and `configs/site.yaml` are owned by later workstreams; their
  pydantic loaders and slots in the config-loading test already exist.
- The recorded-ASR and MOS fixture sets cover `pa` (plus `vi` for normalisation);
  other languages gain fixtures from real data in later epics.
