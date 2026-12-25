# Polyglot TTS Lab

Polyglot TTS Lab teaches an open text-to-speech model eight languages it was never taught: Punjabi, Tamil, Bengali, Urdu, Persian, Ukrainian, Vietnamese and Romanian. Each language gets a small add-on (a LoRA adapter), trained on at most three hours of public speech on a single Apple M5 laptop. To check the result, a speech recogniser writes down what it hears, and its mistakes are counted before and after: with the adapters it makes far fewer in every language ([Results](#results)).

Speaker similarity and predicted naturalness are measured too, and blind rating kits are ready for native speakers, but none has rated the voices yet. The speech is served over a streaming WebSocket API, benchmarked under load.

## Results

<!-- results:start -->
Results pending: `ptl report --readme README.md` fills this block from the committed `results/`.
<!-- results:end -->

In Punjabi the adapter scores better than the real recordings. That doesn't mean it sounds better than a person: the recogniser is weak in Punjabi, and its own mistakes hide the difference ([details](docs/evidence/run-comparison.md)).

**Speed:** this is not yet a real-time system on a laptop. The first sound takes longer than the 0.8 s target, and long sentences can pause while they play. The measured figures, also with several listeners at once, are in [results/REPORT.md](results/REPORT.md#benchmarks).

**Where this ran:** the eight adapters were all trained on one Apple M5 laptop, and the results table and the benchmarks are measured there. A cloud GPU is used only for the [study of how much training data a language needs](docs/scaling.md).

## Listen

Sample grid, base against fine-tuned for every language: <https://broiisapro.github.io/polyglot-tts-lab/>. The page shows no clips until rendered audio is committed under `site/audio/`.

<!-- video -->

## Quickstart

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). No key or account is needed for any step here.

```bash
git clone https://github.com/broiisapro/polyglot-tts-lab.git && cd polyglot-tts-lab
uv sync --frozen --extra mlx                       # -> exit 0
```

The same command works on Linux, where the Mac-only parts are left out by themselves. The tests and the server with test sounds run there; the training settings are for a Mac.

These need no model weights. The first command after installing can take up to a minute before it prints anything; later ones are quicker.

```bash
uv run ptl doctor                                  # -> machine, device and cached weights; last line "DOCTOR OK"
uv run pytest -m "not model and not slow" -q       # -> "N passed" with 0 failed, 0 errors
uv run ptl data leakage-check --fixtures           # -> "LEAKAGE 0"
uv run ptl report --check                          # -> "REPORT UP TO DATE"
uv run ptl report --gate                           # -> "GATE PASS improved=<k>/8 mean_cer_rel_change=-<x>%"
uv run ptl site build && uv run ptl site check     # -> "SITE OK 0x0x0" without rendered audio, "SITE OK 8x2x5" with it
uv run ptl mos aggregate --kit fixture --ratings tests/fixtures/mos   # -> "MOS OK langs=1 raters=4 excluded=1"
```

To try the server without any weights, start it with the fake engine. It makes test sounds, not speech.

```bash
uv run ptl serve --engine fake --port 8000 & sleep 40
uv run ptl say --text "ਸਤ ਸ੍ਰੀ ਅਕਾਲ" --lang pa --stream --out /tmp/test-sound.wav
                                                   # -> "ttfa_ms=<int> rtf=<float> seconds=<float>"
kill %1
```

These need real weights. The first run downloads the pinned weights into the Hugging Face cache (about 3.2 GB for the base model, plus recogniser and scorer checkpoints). Speaking with the fine-tuned system also needs trained adapters in `artifacts/adapters/`, which are not in the repository (see [Reproduce one language](#reproduce-one-language)).

```bash
uv run ptl smoke                                   # -> last line "SMOKE OK"
uv run pytest -m model -q                          # -> 0 failed
uv run ptl serve --port 8000 & sleep 40            # loads the model; log line "READY device=mps"
curl -s localhost:8000/healthz                     # -> JSON with "status":"ok" and the languages
uv run ptl say --text "ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਤੁਹਾਡਾ ਕੀ ਹਾਲ ਹੈ?" --lang pa --stream --out /tmp/pa.wav   # needs the pa adapter
                                                   # -> "ttfa_ms=<int> rtf=<float> seconds=<float>"
uv run python -c 'import soundfile as s; i=s.info("/tmp/pa.wav"); assert i.samplerate==24000 and i.channels==1 and i.duration>1'
uv run ptl bench --concurrency 1,4,16 --requests 32 --out /tmp/bench.json --url ws://127.0.0.1:8000
                                                   # -> table with 3 rows; "BENCH OK errors=0"
                                                   # 32 sentences at each level: it takes a while
kill %1
```

`ptl report`, `ptl site build` and `ptl site check` read the committed `results/` and `site/audio/` trees. The unit tests run offline on CPU.

`--extra mlx` installs the Apple-silicon Whisper backend (`mlx-whisper`); on other platforms the CPU `faster-whisper` backend is available instead. Optional extras: `export` (coremltools, onnxruntime), `watermark` (audioseal), `integrations` (livekit-agents), `demo` (gradio, spaces) and `cloud` (modal).

### Reproduce one language

This downloads data and weights and trains on an Apple-silicon GPU (needs real weights). The extended tokenizer is already committed in `assets/tokenizer/`, so there is nothing to build there. Training takes hours per language on an M5 with 32 GB ([times of the eight runs](docs/training.md#the-runs)), and downloading, preparing and scoring come on top.

```bash
uv run ptl data fetch-fleurs --lang pa
uv run ptl data build --lang pa
uv run ptl data leakage-check
uv run ptl train precompute --lang pa
uv run ptl train --config configs/train/pa.yaml
uv run ptl eval --lang pa --systems gt,base,ft
```

Ukrainian is different, because it trains on Common Voice. Download the Ukrainian Scripted Speech 27.0 set from [Mozilla Data Collective](https://mozilladatacollective.com) (it needs an account), unpack it, and run `uv run ptl data prep-cv --lang uk --archive <folder>` in place of `ptl data build`.

## How it works

```mermaid
flowchart LR
  F["FLEURS (CC-BY-4.0)"] -->|"pa ta bn ur fa vi ro"| D["ptl data<br/>eval subsets + train manifests"]
  CV["Common Voice v27.0 (CC0-1.0)<br/>uk"] --> D
  D --> T["ptl model extend-tokenizer<br/>new graphemes + 8 language tokens"]
  T --> W["warm start<br/>new text rows"]
  W --> L["LoRA r=32 on t3.tfmr<br/>+ new text_emb / text_head rows"]
  L --> TR["ptl train<br/>one adapter per language"]
  TR --> A["artifacts/adapters/&lt;lang&gt;"]
  A --> E["ptl eval on FLEURS<br/>CER/WER, SIM, UTMOS"]
  A --> S["ptl serve<br/>WebSocket streaming"]
  E --> R["results/ -> REPORT.md"]
  S --> B["results/bench/"]
  B --> R
  R --> P["ptl site build<br/>GitHub Pages"]
```

- **One shared extended tokenizer.** `ptl model extend-tokenizer` adds every missing NFC grapheme plus one language token per target language to the multilingual grapheme tokenizer; existing ids never move.
- **Warm start.** New rows start from related rows instead of noise: Gurmukhi, Tamil and Bengali use the same Unicode-block offset into Devanagari; Perso-Arabic, Cyrillic and Latin-diacritic letters use explicit tables; unmapped rows fall back to the mean row with a warning.
- **Per-language LoRA.** Each adapter is LoRA r=32, alpha=64, dropout 0.05 on the `q_proj,k_proj,v_proj,o_proj` projections of `t3.tfmr`, plus only the new text-embedding and text-head rows for that language (original rows stay frozen). Activating an adapter restores all other languages' new rows, so Urdu and Persian can share letters without cross-talk.
- **Serving.** FastAPI + uvicorn, one worker thread owning the model, one adapter swap per request, incremental T3 decoding with chunked vocoding and a Perth watermark on every output.

More detail: [docs/architecture.md](docs/architecture.md), [evaluation](docs/eval-rigour.md), [latency](docs/latency.md), [scaling study](docs/scaling.md), [dialogue](docs/dialogue.md), [voice-agent integrations](docs/integrations.md) and [how it is tested](docs/testing.md), including a second calculation of the published numbers.

## Languages and data sources

Training uses at most 3.0 hours per language. Evaluation uses 100 seeded FLEURS test utterances per language (2–15 s, one per sentence, seed 1337).

| Code | Language | Script | Training source | Data licence |
| --- | --- | --- | --- | --- |
| `pa` | Punjabi | Gurmukhi | FLEURS train | CC-BY-4.0 |
| `ta` | Tamil | Tamil | FLEURS train | CC-BY-4.0 |
| `bn` | Bengali | Bengali | FLEURS train | CC-BY-4.0 |
| `ur` | Urdu | Perso-Arabic | FLEURS train | CC-BY-4.0 |
| `fa` | Persian | Perso-Arabic | FLEURS train | CC-BY-4.0 |
| `uk` | Ukrainian | Cyrillic | Common Voice Scripted Speech v27.0 | CC0-1.0 (never redistributed) |
| `vi` | Vietnamese | Latin + diacritics | FLEURS train | CC-BY-4.0 |
| `ro` | Romanian | Latin + diacritics | FLEURS train | CC-BY-4.0 |

FLEURS-trained languages are trained in-domain with the evaluation corpus, so their gains are labelled as such in the report; Common Voice is used only for `uk` (FLEURS is used for the other seven languages, including `vi` and `ro`).

**Sources and licences:**

- [FLEURS](https://huggingface.co/datasets/google/fleurs) (`google/fleurs`, CC-BY-4.0): evaluation subsets, bench texts, site sentences, fixtures, and training data for `pa`, `ta`, `bn`, `ur`, `fa`, `vi`, `ro`. Bundled fixture attribution is in [tests/fixtures/ATTRIBUTION.txt](tests/fixtures/ATTRIBUTION.txt) and [bench/ATTRIBUTION.txt](bench/ATTRIBUTION.txt). Its sentences come from [FLoRes-101](https://huggingface.co/datasets/facebook/flores) (CC BY-SA 4.0).
- [Common Voice Scripted Speech v27.0](https://mozilladatacollective.com) (CC0-1.0): training data for `uk`. Audio is never redistributed; speaker ids are stored only as salted SHA-256 hashes.
- [Chatterbox-Multilingual V3](https://huggingface.co/ResembleAI/chatterbox) (`ResembleAI/chatterbox` pinned revision, MIT): base model.
- `mlx-community/whisper-large-v3-mlx` (MIT): ASR round-trip; `faster-whisper` is the CPU fallback.
- `microsoft/wavlm-base-plus-sv` ([CC BY-SA 3.0](https://github.com/microsoft/UniSpeech/blob/main/LICENSE), used only to score) and `speechbrain/spkrec-ecapa-voxceleb` (Apache-2.0): speaker similarity.
- [UTMOS22 strong](https://github.com/tarepan/SpeechMOS) (`tarepan/SpeechMOS:v1.2.0`, MIT): predicted naturalness.
- [AudioSeal](https://github.com/facebookresearch/audioseal) (`audioseal` 0.2.1, MIT): second watermarker in the robustness study, compared with Perth.
- [CLDR](src/polyglot_tts/text/cldr/README.md) 49.1 number rules ([Unicode licence](src/polyglot_tts/text/cldr/LICENSE)): writing numbers as words.

The licence of every model, dataset and dependency, and the open points, are in the [release checklist](docs/release-v1.0.0.md).

Pinned revisions live in [configs/model.yaml](configs/model.yaml) and [configs/eval.yaml](configs/eval.yaml); per-language settings live in [configs/languages/](configs/languages).

## Evaluation methodology and caveats

- Every system is scored on the same 100-utterance FLEURS test subset per language with the same text, voice and per-utterance seed. The ground-truth row (`gt`) is Whisper-large-v3 on the real FLEURS audio, i.e. the measurement floor; a fine-tuned CER below it is flagged.
- Whisper language is always forced, never auto-detected. CER/WER are corpus-level after our normaliser, with 95 % bootstrap confidence intervals over utterances (1,000 resamples, seed 1337).
- Speech ends when one sound repeats three times in a row. The base model's own code stops at two, which cut sentences off in the middle. The change applies to the base and fine-tuned systems alike, and `--repetition-stop 2` brings the old rule back. The comparison, including where the new rule falls short of its limits, is in [docs/evidence/stop-rule.md](docs/evidence/stop-rule.md).
- Speaker similarity (WavLM and ECAPA) is cosine similarity against the preset voice's anchor clip, which is itself base-model output; it is not directly comparable with Seed-TTS-eval's SIM.
- UTMOS (`utmos22_strong`) was trained on English speech, so it is reported as a relative base-vs-fine-tuned proxy with that caveat, not an absolute MOS.
- A native-speaker mini-MOS over the bundled preset voice is collected through blind rating kits (`ptl mos kit` / `ptl mos aggregate`) and reported separately. No listener ratings are in the results yet.
- The quality gate (`ptl report --gate`) passes only if the fine-tuned system has lower corpus CER than the base in at least 6 of 8 languages and the mean CER over the eight languages falls by at least 30 %.

## Serving and benchmarks

`ptl serve` starts the FastAPI server with `/healthz`, `/v1/voices`, `/v1/languages`, `POST /v1/tts` and `WS /v1/stream`. The server exposes preset voices only, accepts no audio input, and returns watermarked audio. `ptl say` streams one sentence over the WebSocket and prints `ttfa_ms`, `rtf` and `seconds`; `ptl bench` drives concurrent clients at the requested concurrency levels and writes `results/bench/<chip-slug>.json` with TTFA and RTF percentiles, errors, throughput and the streamed watermark detection rate.

### Voice-agent integrations

The Pipecat and LiveKit Agents plugins live under `integrations/` and speak the same `/v1/stream` protocol. Each has its own project environment (`integrations/pipecat` needs a different `soundfile` pin from the root project); the root `integrations` extra installs `livekit-plugins-polyglot`.

These run against the fake engine and need no weights:

```bash
uv sync --frozen --extra mlx --extra integrations
uv run ptl serve --engine fake --port 8000 &
uv run pytest integrations/livekit -q
uv run --project integrations/pipecat python integrations/pipecat/examples/foundational.py --text-only-check
uv run --project integrations/pipecat pytest integrations/pipecat -q
kill %1
```

### Loading adapters from the Hugging Face Hub

`ptl publish-adapters` uploads the trained adapters and tokenizer assets to `<hf-user>/polyglot-tts-lab-adapters` with the layout `<lang>/` (`meta.json`, `text_rows.safetensors`, `lora/…`), `tokenizer/…`, a `LICENSE` and a generated `README.md` model card. This project's adapters go to `broiisapro/polyglot-tts-lab-adapters` with version 1.0.0; until then the two commands below find nothing. `ptl eval` and `ptl serve` accept that Hub path directly through `--adapter` (append `@<revision>` to the language path to pin a snapshot); `ChatterboxSynth.from_config(adapter_dir="hf://…")` does the same in Python. The commands need real weights:

```bash
uv run ptl eval --lang pa --adapter hf://broiisapro/polyglot-tts-lab-adapters/pa --out /tmp/pa.json
uv run ptl serve --adapter hf://broiisapro/polyglot-tts-lab-adapters/pa --port 8000
```

`ptl say` works in two modes: without `--adapter` it is a client for an already-running server (adapters are selected server-side via `ptl serve --adapter`); with `ptl say --adapter <dir|hf://…>` it starts a one-shot local server using that adapter, synthesises the sentence and shuts the server down.

## Why no voice cloning

The demo and API accept no reference audio anywhere: there is no upload box, no voice-cloning input and no endpoint that takes audio. Outputs use the bundled preset voice from [voices/registry.yaml](voices/registry.yaml) and carry the Perth implicit watermark. This keeps the project usable with public data and without impersonating real people.

## Repository layout

```
configs/                 model, eval, site, language, training and scaling YAML
src/polyglot_tts/        Python package and `ptl` CLI
  data/                  FLEURS / Common Voice preparation, code-switch sets, leakage checks
  model/                 tokenizer extension, warm start, LoRA, loader, synthesis, batching, export, dialogue
  train/                 precompute cache, trainer, smoke pipeline
  eval/                  ASR, CER/WER, speaker similarity, UTMOS, report, code-switch, watermark, scaling
  serve/                 FastAPI WebSocket server, client, benchmark
  site/                  Jinja2 static sample grid
  mos/                   blind rating kits, statistics, aggregation
  publish/               Hugging Face Hub adapter upload and model card (`ptl publish-adapters`)
  scale/                 one scaling-study budget at a time, locally or on Colab (`ptl scale`)
  cloud/                 cloud-GPU scaling runner (`ptl cloud plan|run`) with spend guard
  text/                  the single evaluation normaliser, and numbers written as words
integrations/            voice-agent plugins, each with its own project environment
  pipecat/               `pipecat-polyglot-tts` Pipecat 1.18 service and foundational example
  livekit/               `livekit-plugins-polyglot` LiveKit Agents 1.8 plugin and example agent
  conformance/           shared WebSocket protocol conformance suite
space/                   ZeroGPU Gradio demo (`app.py`, pinned requirements, tests, voice registry)
tests/                   pytest suite (fixtures, recorded ASR, fake synth)
docs/                    one page per system, and recorded evidence
data/eval/codeswitch/    committed draft code-switch sets (pending native review)
bench/                   benchmark sentences (FLEURS validation, CC-BY-4.0)
voices/                  preset voice registry
.github/                 workflows: ci.yml (lint, test, integrations), attribution.yml, secrets.yml, pages.yml
```

`results/` and `assets/tokenizer/` are committed outputs of the training and evaluation runs, and `site/audio/` is where rendered clips go. Local data, model caches, adapters and run artifacts live under `data/` and `artifacts/` and are never committed, nor is `.env`.

## Limitations

- Numbers written as digits often come out garbled. Adding `spell_out_numbers: true` to [configs/model.yaml](configs/model.yaml) writes them as words first. It is off by default, and the results are measured without it.
- Punjabi is covered in Gurmukhi only, not in Shahmukhi, the script used in Pakistan.
- There is one voice, shared by all eight languages.
- The base model is tuned with small per-language LoRA adapters and a tiny fraction of trainable text rows; it is not retrained from scratch.
- FLEURS has no speaker ids, so FLEURS-trained speakers may overlap across train and validation splits; speaker-disjoint splits apply only to Common Voice languages.
- FLEURS-trained languages are evaluated in-domain; compare them with the Common Voice languages accordingly.
- The MOS is a small mini-MOS with a handful of native raters per language, and no ratings have been collected yet.
- The sample grid is hosted on GitHub Pages. Live serving is local-only; there is no always-on public API server.

## Do you speak one of these languages?

Your ears are what's missing. For Punjabi, Tamil and Urdu there is a [listening test](docs/listening-test.md) of about 15 minutes. Its rating pages aren't online yet. To ask for the link, or to report a word that is pronounced wrongly in any of the eight languages, [open an issue](https://github.com/broiisapro/polyglot-tts-lab/issues) with the sentence.

## How AI tools were used

AI coding agents wrote most of the code, tests and documentation in this repository. One of them also planned the work, reviewed it and drafted this section at my request. I set the goal and the limits, made the decisions below, provided the machine and the accounts, and approved what was published.

**What I decided**

- The eight published adapters are trained on my own laptop. A cloud GPU is used only for the study of how much training data a language needs, and the results say which is which.
- The repository went public before it was finished, so the unfinished parts and the corrections are in its history.
- When a result looked wrong, we found out why and measured again instead of publishing it. There was no deadline that was worth a worse answer.
- I asked for an independent audit of the whole codebase, not only of the latest changes. That audit is the reason all eight languages were trained a second time.

**What the agents got wrong, and how it came out**

- The trainer kept the last checkpoint instead of the best one, and training text had lost its punctuation. The audit found both.
- One of the fixes after that audit made things worse. Training started each clip with one start marker, while the model generates speech after two. The first retrained language, Ukrainian, went from an error rate of 0.179 to 0.318. Comparing it with the old model exposed the fault. With that and a second fault fixed, it came back to 0.181. (These three were measured before the change to the rule in the last point below, so they don't match the results table.)
- Half-precision training was 1.44 times faster, but its validation loss was 2.28% worse against a limit of 2%, so it wasn't used.
- Many clips were cut off in the middle of a sentence, in the base model and the fine-tuned one alike. The cause was a rule in the base code that stops speech as soon as one sound repeats.

**How to check it yourself**

Every result in this README comes from files in `results/`, and `uv run ptl report --check` fails if the report doesn't match them. The numbers in the history above are recorded in [docs/training.md](docs/training.md).

## Licence

[MIT](LICENSE). The base model is MIT; adapters are released under MIT with a model card crediting the training data sources and licences.
