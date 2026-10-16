# Epic 01 — Phase 1 workstreams

Epic 01 builds the five Phase 1 workstreams behind the frozen contracts from Epic 00: data preparation, model and training, evaluation, streaming serving, and the static demo with mini-MOS. Everything in this epic runs on fixtures and fake engines; real weights, datasets, adapters and benchmarks belong to the integration epic that follows.

## Goal

Turn the Epic 00 contracts into working commands with offline tests: FLEURS and Common Voice preparation, tokenizer extension with warm-started rows and LoRA training, the two-phase FLEURS evaluation with CER/WER, SIM and UTMOS, the streaming WebSocket server with a benchmark, the static sample grid, and the blind MOS kit, rater page and aggregation. Nothing in this epic writes to `results/`.

## How it works

### Data (`ptl data`)

- `ptl data fetch-fleurs --lang pa` downloads the pinned FLEURS test Parquet, keeps 2–15 s clips with one clip per sentence, picks 100 seeded sentence ids and writes `data/eval/fleurs100/pa.jsonl` plus 16 kHz WAVs. Output: `FLEURS pa: 100 items -> data/eval/fleurs100/pa.jsonl sha256=d387a6f0…`; re-runs are byte-identical.
- `ptl data bench-texts` writes the committed `bench/texts.jsonl` from the validation split (8 sentences per language, 64 rows).
- `ptl data prep-cv --lang uk --archive <dir>` filters a Common Voice archive (`up_votes ≥ 2`, no down votes, 2–12 s, 10–200 characters, no digits, UTMOS ≥ 2.5), caps one speaker at 10 %, makes a speaker-disjoint val split and writes 16 kHz WAVs plus manifests with salted speaker hashes.
- `ptl data build --lang pa` does the same for `train_source: fleurs` languages from the FLEURS train split; the real `pa` run printed `FLEURS train pa: train=1041 val=21 hours=2.94`, `excluded: duration=408`.
- `ptl data leakage-check` prints `LEAKAGE 0` and exits 0 only when no eval `text_norm` appears in a train or val manifest and no `utt_id` appears in more than one split; `--fixtures` checks the bundled trees.
- `ptl data stats` prints hours, clip and speaker counts, character inventory and tokenizer coverage, e.g. `pa hours=2.72 clips=1095 speakers=1095 chars=98 uncovered=n/a` (`uncovered` needs `assets/tokenizer/mtl_extended.json`).

### Model and training (`ptl model`, `ptl train`, `ptl smoke`)

- `ptl model extend-tokenizer` adds every missing NFC grapheme plus one language token per target language to the multilingual grapheme tokenizer with a `token → id → language → warm-start source` table. On the `pa` fixtures: `base vocab: 2454`, `extended vocab: 2508`, `new tokens: 54 (49 graphemes, 5 language tokens)`; re-runs are byte-identical and existing ids never move.
- Warm start: `unicode_offset` maps Gurmukhi/Tamil/Bengali to Devanagari at the same block offset; Perso-Arabic, Cyrillic and Latin-diacritic letters use the per-language `table` mapping; language tokens initialise from the proxy token; anything unmapped falls back to the mean of existing rows with a warning.
- `ptl train precompute --lang pa` caches 25 Hz S3 speech tokens, a 256-d voice-encoder embedding and a conditioning prompt (≤ 150 tokens, from another clip of the same speaker when one exists) per row, with a manifest hash for staleness: `precompute pa: 20 utts (rebuilt) in 9.2s`.
- `ptl train --config configs/train/pa.yaml` trains one LoRA adapter (r 32, α 64, q/k/v/o on `t3.tfmr`) plus only the new text-embedding and text-head rows, fp32 on MPS, seed 1337. Checkpoints carry the optimizer, scheduler and RNG state; the best-by-val-loss adapter lands in `artifacts/adapters/<code>/` with `meta.json`.
- `ptl smoke` runs the whole pipeline on the `pa` fixtures and prints `SMOKE OK`; `artifacts/smoke/report.json` holds the transcripts and CERs.
- `ptl doctor` prints python, torch, device, the runtime chip string, GPU cores, disk and cached weights, ending with `DOCTOR OK`.

### Evaluation (`ptl eval`, `ptl report`)

- `ptl eval --lang pa --systems gt,base,ft` runs phase 1 (synthesise base and ft for the 100-utterance subset with one shared per-utterance seed) and phase 2 (score with a forced-language Whisper-large-v3, WavLM and ECAPA speaker similarity and UTMOS), then writes `results/eval/pa.json` and `results/eval/pa.utts.jsonl`. Fake runs record null SIM/UTMOS; a base-only real run works before adapters exist.
- `ptl report` renders the deterministic `results/REPORT.md`: per-language table with GT/base/ft CER, relative change, SIM ×2, UTMOS, an average row, the benchmark tables, MOS rows when `results/mos/` exists, and provenance.
- `ptl report --check` prints `REPORT UP TO DATE`; `ptl report --gate` prints `GATE PASS improved=k/8 mean_cer_rel_change=±x%` against the §12 thresholds (≥ 6 languages improved, ≤ −30 % mean change) with a 1e-9 float tolerance.

### Serving (`ptl serve`, `ptl say`, `ptl bench`)

- `ptl serve [--engine chatterbox|fake]` starts FastAPI on 127.0.0.1:8000 with `/healthz`, `/v1/voices`, `/v1/languages`, `POST /v1/tts` and `WS /v1/stream`; the log line `READY device=<device>` marks the worker's synthesizer load. No endpoint accepts audio.
- `ptl say --text "…" --lang pa --stream --out out.wav` streams over the WebSocket and prints `ttfa_ms=<int> rtf=<float> seconds=<float>`. The root CLI also accepts `--url` for a server on another host or port.
- `ptl bench --concurrency 1,4,16 --requests 32 [--url …] [--texts …]` drives concurrent WebSocket clients, writes `results/bench/<chip-slug>.json` (with `gpu_cores` as its own field) and prints the level table plus `BENCH OK errors=0`. Real benchmarks run on an idle machine in the integration epic.

### Site and MOS (`ptl site`, `ptl mos`)

- `ptl site render-audio [--engine chatterbox|fake]` synthesises base and ft clips for every language and writes 64 kbps MP3s to `site/audio/<code>/<system>/<sentence_id>.mp3` plus `sentences.json` with the text and English gloss: `RENDER OK languages=8 clips=80 -> site/audio`. Seeds follow the evaluation policy so the clips match what `ptl eval` scored.
- `ptl site build` renders `site/dist/index.html`: the 8×2×5 grid of HTML5 players, the per-language metric row from `results/eval/<code>.json`, the benchmark table, the "Preset voices only" notice and the FLEURS CC-BY-4.0 attribution, with one local stylesheet and no external hosts. `ptl site check` verifies every referenced file exists and is under 200 KiB, then prints `SITE OK 8x2x5`.
- `ptl mos kit --langs pa,ta,ur --items 20` writes one blind kit per language under `mos/kits/<lang>-<items>/`: `items × {gt, base, ft}` MP3s with opaque item ids and a fixed-seed shuffle, `kit.json` (visible fields only) and `key.json` (the private system mapping), plus a static rater page under `site/dist/mos/<kit_id>/` that shuffles per rater, collects the 1–5 scores plus the native/headphone answers, and downloads `ratings_<rater_id>.json` without any network call.
- `ptl mos aggregate --kit <kit_id> --ratings <dir>` resolves the kit, validates every rater file, excludes non-native raters and raters whose gt mean is below 3.0, and writes `results/mos/<code>.json` with per-system MOS and 95 % t-intervals over rater means. The fixture run prints `MOS OK langs=1 raters=4 excluded=1`.

## Key decisions and reasoning

- **Base vs fine-tuned tokenisation (D-52).** The honest "before" condition keeps the upstream `MTLTokenizer` defaults (lowercase, NFKD) and the proxy language token, so unknown graphemes map to UNK. The fine-tuned condition encodes NFC with the extended tokenizer and the target language token so the warm-started, trained rows are actually used. Language tokens already in the base vocabulary (`[ta]`, `[vi]`, `[ro]`) keep their original ids and frozen rows.
- **The training loss is computed by the trainer.** Upstream `T3.loss` feeds `(B, L, V)` logits to `F.cross_entropy` and raises; the trainer transposes the logits itself, builds a fresh `T3Cond` every step (`prepare_conditioning` mutates it), and uses `weight_decay=0.0` because AdamW's decoupled decay would move the masked original rows.
- **Row restore semantics.** LoRA adapters live on `t3.tfmr`; the new text rows live in one shared table. Activation restores every other new id to its pristine warm-started value and then writes the target language's rows, so Urdu and Persian can share letters without bleeding. Checkpoints store every new row (the text-head softmax gives gradients to rows of absent languages); a published adapter stores only its language's rows.
- **Two-phase evaluation.** Phase 1 synthesises every non-gt system to `artifacts/eval_audio/<lang>/<system>/<utt_id>.wav` and skips existing files, so runs resume; the synthesizer is released before phase 2 loads ASR, WavLM, ECAPA and UTMOS. This keeps peak memory low on the shared 32 GB machine and never holds Chatterbox and Whisper-large-v3 resident together.
- **Single-worker engine.** One dedicated thread owns the model; requests enter a bounded `asyncio.Queue` (depth 32), and adapter or row switches happen only on that thread because MPS is not thread-safe. A full queue returns `busy` (HTTP 503 / WS error) instead of queueing unboundedly, and offline `synthesize()` runs on the same worker so the event loop never touches the model.
- **Cancel semantics (D-43).** Cancelling closes the chunk generator; the producer checks for closure at least once per decoded token and does at most one chunk of extra work, then the worker is free for the next request. A job cancelled while queued is skipped without touching the synthesizer.
- **FLEURS speaker ids and duration window (D-41, D-51).** FLEURS has no speaker ids, so each clip is its own speaker: `speaker_id = sha256(salt + utt_id)[:16]`, conditioning prompts come from the same clip, and speaker-disjointness plus the per-speaker cap apply only to Common Voice. FLEURS-train manifests keep 2–15 s (the FR-1.1 evaluation window) while Common Voice keeps 2–12 s; under the wider window `pa` moved from 2.67 h to the 3.0 h cap.
- **Base-only synthesis before the integration assets exist (#50).** `ChatterboxSynth` starts without tokenizer assets: `system="base"` works for all eight languages, and `system="ft"` raises `UnsupportedLanguageError("no fine-tuned adapter for <lang>")`, which the server maps to a `unsupported_language` error. A missing adapter is a clear error, never a silent fallback to base.
- **Site sentences come from the evaluation subset.** `configs/site.yaml` lists the ids to prefer; ids that do not resolve fall back to the subset's own order. `render-audio` writes a `sentences.json` manifest next to the MP3s so `site build` works from a fresh clone with no `data/` directory, and clips are restricted to the utterances `results/eval/<code>.utts.jsonl` actually scored. Before real data exists the command falls back to the committed FLEURS validation sentences in `bench/texts.jsonl`.
- **The site check counts what the page plays.** `ptl site check` derives `8x2x5` from the referenced clip paths so the printed grid cannot drift from the page, and it rejects files ≥ 200 KiB and external scripts or stylesheets.
- **MOS statistics without SciPy.** The 95 % t-interval is computed from the regularized incomplete beta function (continued fractions plus bisection) and checked against published table values. MOS is the mean of per-rater means; a rater with no gt scores cannot pass the attention check and is excluded.
- **Blindness by construction.** Kit item ids are opaque and shuffled with a fixed kit seed; the rater page embeds only `item_id`, `audio` and `text`, never the system mapping or `key.json`, and re-shuffles per rater from a seed derived from `kit_id` and the rater id.

## Interfaces for future epics

CLI commands and their observable output:

| Command | Output / exit |
|---|---|
| `ptl data fetch-fleurs --lang <code>` | `FLEURS <code>: 100 items -> … sha256=…` |
| `ptl data prep-cv --lang <code> --archive <dir>` | `CV <code>: train=… val=… hours=… speakers=…` |
| `ptl data build --lang <code>` | `FLEURS train <code>: train=… val=… hours=…` |
| `ptl data leakage-check` | `LEAKAGE 0`, exit 0 |
| `ptl data stats` | one line per language |
| `ptl data bench-texts` | `WROTE bench/texts.jsonl rows=64` |
| `ptl model extend-tokenizer` | vocab sizes, new-token table, fallback warnings |
| `ptl train precompute --lang <code>` | `precompute <code>: N utts (rebuilt) in Xs` |
| `ptl train --config configs/train/<code>.yaml` | losses, `best_val_loss`, adapter path |
| `ptl smoke` | `SMOKE OK` |
| `ptl doctor` | `DOCTOR OK` |
| `ptl eval --lang <code>` | `EVAL <code> n_utts=… gt_cer=… base_cer=… ft_cer=…` |
| `ptl report`, `ptl report --check`, `ptl report --gate` | report render, `REPORT UP TO DATE`, `GATE PASS|FAIL …` |
| `ptl serve [--engine …]` | log `READY device=…` |
| `ptl say --text … --lang … --out …` | `ttfa_ms=… rtf=… seconds=…` |
| `ptl bench --concurrency 1,4,16` | table + `BENCH OK errors=0` |
| `ptl site render-audio` | `RENDER OK languages=8 clips=80 -> site/audio` |
| `ptl site build` | `SITE BUILT 8x2x5 -> site/dist` |
| `ptl site check` | `SITE OK 8x2x5` |
| `ptl mos kit --langs … --items …` | one `KIT <kit_id> …` line per language |
| `ptl mos aggregate --kit … --ratings …` | `MOS OK langs=1 raters=4 excluded=1` |

Committed result formats: `data/eval/fleurs100/<code>.jsonl` (`EvalItem`), `data/processed/<code>/{train,val}.jsonl` (`ManifestRow`), `results/eval/<code>.json` (`EvalSummary`) with `<code>.utts.jsonl` per-utterance rows, `results/bench/<chip-slug>.json` (`BenchReport`, now with `gpu_cores`), `results/mos/<code>.json` (`MosResult`), `results/REPORT.md`, `site/audio/**` plus `site/audio/sentences.json`, `assets/tokenizer/{mtl_extended.json,added_tokens.json}`, and the MOS kit documents (`MosKit`, `MosKey`, `MosRatings`).

The integration epic must run, in order: download the Common Voice v27.0 archives for uk/vi/ro; `ptl data fetch-fleurs` and `ptl data build`/`prepare-cv` for all eight languages; `ptl model extend-tokenizer` once over every language and commit `assets/tokenizer/`; training serially per language; `ptl eval` per language; `ptl bench` on an idle machine; `ptl site render-audio` with the real engine; `ptl site build`; `ptl mos kit` for the chosen languages; commit `results/**` and `site/audio/**`; then finalise the README (including the human-written AI-usage section) and the model card.

## Deviations from the plan

- `tests/test_cli.py` started as a hard-coded stub list that every implemented command had to edit. #47 replaced it with a test derived from the Typer app, so implementing a command no longer touches a shared test file.
- `configs/site.yaml` stays within the frozen `SiteConfig` (sentence count and ids only). The repo/report/adapter links are constants in `polyglot_tts/site/build.py` with `--repo-url` and `--adapters-url` overrides; moving them into the config needs a contract PR.
- Epic 01 renders the grid from the committed `bench/texts.jsonl` validation sentences because no FLEURS test subset is on disk yet; the integration epic fills real ids and re-renders. The grid is a preview, not the final demo.
- The FLEURS-train window is 2–15 s (D-51) rather than the 2–12 s the Common Voice filters use, so `train_hours` binds for `pa`.
- The real-engine factory was corrected after the first implementation pass: `ptl eval --engine chatterbox` builds `ChatterboxSynth.from_config(...)` (a bare constructor call raises `TypeError`), the ASR unit test injects a stub `mlx_whisper` so the default run passes without the `mlx` extra, and a cached anchor clip can no longer hide the anchor-synthesis path in tests.
- Bench output defaults to `results/bench/<chip-slug>.json` instead of a hard-coded `apple-m5.json`; `gpu_cores` became a schema field of its own instead of a suffix on `os`, and the machine probes fall back to portable values off macOS.
- `results/**` stays empty in this epic by design (D-46): the report, site and gate tests run against `tests/fixtures/results`, and the first real results land in integration.

## Known limitations and deferred items

- No real data, adapters, evaluations or benchmarks: only `pa` was prepared from real FLEURS data, no tokenizer assets are committed, no adapter was trained beyond the 20-step smoke run, and every number in `tests/fixtures/results` is synthetic.
- Fine-tuned synthesis and evaluation need trained adapters; until then `system="ft"` raises `no fine-tuned adapter for <lang>` and `ptl eval --systems gt,base,ft` fails without adapter metadata (base-only runs work).
- The site grid shows FLEURS validation sentences and fake-engine audio until the integration epic renders real clips; the adapter link points at a placeholder search URL.
- `ptl site build` needs an evaluation summary for every grid language, and `ptl mos kit` needs real gt audio from the eval subset; both therefore require the integration data.
- The MOS kit requires every rater to score every clip before the download unlocks, and aggregation treats a rater with no gt scores as excluded. MOS numbers ship in a v1.0.x patch once at least three raters have submitted for the default languages (pa, ta, ur) — v1.0.0 is not blocked on them.
- UTMOS is an English-trained proxy reported with that caveat; SIM uses WavLM/ECAPA anchors and is not comparable with Seed-TTS-eval's SIM.
- `max_steps` is provisional (3,000 from a loaded-machine spike) until the idle-machine re-measure at the start of Epic 02 (cap 4,000); bf16 is implemented but not adopted until a matched fp32-vs-bf16 A/B on an idle machine.
- `ptl smoke` and `-m model` tests need the cached weights (~3.2 GB Chatterbox plus ASR and scorer weights); CI runs CPU unit tests offline only.
- The streamed watermark detection rate is recorded but has no Phase 1 threshold; adapter publishing (`ptl publish-adapters`) is a ship-time step.
