# Polyglot TTS Lab

Polyglot TTS Lab teaches an open text-to-speech model eight languages it has never seen: Punjabi, Tamil, Bengali, Urdu, Persian, Ukrainian, Vietnamese and Romanian. It does this with small LoRA adapters trained on at most three hours of public speech per language, on a single Apple M5 laptop. Every claim is measured: intelligibility (forced-language ASR round-trip CER on FLEURS, with a ground-truth floor), speaker similarity, predicted naturalness and a native-speaker MOS. Everything is served over a streaming WebSocket API whose time-to-first-audio and real-time factor are benchmarked under load.

## Results

<!-- results:start -->
Results pending: `ptl report --readme` fills this block from the committed `results/`.
<!-- results:end -->

## Listen

Sample grid (base vs fine-tuned clips for every language): <https://broiisapro.github.io/polyglot-tts-lab/>

30-second demo video:

<!-- video -->

## Quickstart

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). The first `ptl doctor`, `ptl smoke`, `-m model` or `ptl serve` run downloads the pinned weights into the Hugging Face cache (about 3.2 GB for the base model, plus ASR and scorer checkpoints).

```bash
git clone https://github.com/broiisapro/polyglot-tts-lab.git && cd polyglot-tts-lab
uv sync --frozen --extra mlx                       # -> exit 0
cp .env.example .env                               # no key is required for any step below
uv run ptl doctor                                  # -> "device: mps", "chip: Apple M5", last line "DOCTOR OK", exit 0
uv run pytest -m "not model and not slow" -q       # -> "N passed" with 0 failed, 0 errors; exit 0
uv run ptl data leakage-check --fixtures           # -> "LEAKAGE 0", exit 0
uv run ptl report --check                          # -> "REPORT UP TO DATE", exit 0
uv run ptl report --gate                           # -> "GATE PASS improved=<k>/8 mean_cer_rel_change=-<x>%", exit 0
uv run ptl smoke                                   # -> last line "SMOKE OK", exit 0
uv run pytest -m model -q                          # -> 0 failed; exit 0 (uses cached weights)
uv run ptl serve --port 8000 & sleep 40            # loads model; log line "READY device=mps"
curl -s localhost:8000/healthz                     # -> JSON with "status":"ok" and pa,ta,bn,ur,fa,uk,vi,ro
uv run ptl say --text "ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਤੁਹਾਡਾ ਕੀ ਹਾਲ ਹੈ?" --lang pa --stream --out /tmp/pa.wav
                                                   # -> "ttfa_ms=<int> rtf=<float> seconds=<float>", exit 0
uv run python -c 'import soundfile as s; i=s.info("/tmp/pa.wav"); assert i.samplerate==24000 and i.channels==1 and i.duration>1'
uv run ptl bench --concurrency 1,4,16 --requests 32 --out /tmp/bench.json --url ws://127.0.0.1:8000
                                                   # -> table with 3 rows; "BENCH OK errors=0"; exit 0
kill %1
uv run ptl site build && uv run ptl site check     # -> "SITE OK 8x2x5", exit 0
uv run ptl mos aggregate --kit fixture --ratings tests/fixtures/mos   # -> "MOS OK langs=1 raters=4 excluded=1", exit 0
```

`ptl report`, `ptl site build` and `ptl site check` read the committed `results/` and `site/audio/` trees. `ptl site build` renders a clear empty-state page when results or rendered audio have not been committed yet, and `ptl site check` accepts that page (`SITE OK 0x0x0`); once the data is present they render and validate the full grid. `ptl smoke` and the `-m model` tests are the only steps that need real weights; unit tests run offline on CPU with `HF_HUB_OFFLINE=1`.

`--extra mlx` installs the Apple-silicon Whisper backend (`mlx-whisper`); on other platforms the CPU `faster-whisper` backend is available instead. Optional extras: `export` (coremltools, onnxruntime), `watermark` (audioseal), `integrations` (livekit-agents), `demo` (gradio, spaces) and `cloud` (modal).

### Reproduce one language

```bash
uv run ptl data fetch-fleurs --lang pa
uv run ptl data build --lang pa
uv run ptl data leakage-check
uv run ptl model extend-tokenizer
uv run ptl train precompute --lang pa
uv run ptl train --config configs/train/pa.yaml
uv run ptl eval --lang pa --systems gt,base,ft
```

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

More detail: [docs/architecture.md](docs/architecture.md), [docs/epic-00-foundation.md](docs/epic-00-foundation.md) and [docs/epic-01-workstreams.md](docs/epic-01-workstreams.md).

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

- [FLEURS](https://huggingface.co/datasets/google/fleurs) (`google/fleurs`, CC-BY-4.0): evaluation subsets, bench texts, site sentences, fixtures, and training data for `pa`, `ta`, `bn`, `ur`, `fa`, `vi`, `ro`. Bundled fixture attribution is in [tests/fixtures/ATTRIBUTION.txt](tests/fixtures/ATTRIBUTION.txt) and [bench/ATTRIBUTION.txt](bench/ATTRIBUTION.txt).
- [Common Voice Scripted Speech v27.0](https://mozilladatacollective.com) (CC0-1.0): training data for `uk`. Audio is never redistributed; speaker ids are stored only as salted SHA-256 hashes.
- [Chatterbox-Multilingual V3](https://huggingface.co/ResembleAI/chatterbox) (`ResembleAI/chatterbox` pinned revision, MIT): base model.
- `mlx-community/whisper-large-v3-mlx` (MIT): ASR round-trip; `faster-whisper` is the CPU fallback.
- `microsoft/wavlm-base-plus-sv` (MIT) and `speechbrain/spkrec-ecapa-voxceleb` (Apache-2.0): speaker similarity.
- [UTMOS22 strong](https://github.com/tarepan/SpeechMOS) (`tarepan/SpeechMOS:v1.2.0`, MIT): predicted naturalness.
- [AudioSeal](https://github.com/facebookresearch/audioseal) (`audioseal` 0.2.1, MIT): second watermarker in the robustness study, compared with Perth.

Pinned revisions live in [configs/model.yaml](configs/model.yaml) and [configs/eval.yaml](configs/eval.yaml); per-language settings live in [configs/languages/](configs/languages).

## Evaluation methodology and caveats

- Every system is scored on the same 100-utterance FLEURS test subset per language with the same text, voice and per-utterance seed. The ground-truth row (`gt`) is Whisper-large-v3 on the real FLEURS audio, i.e. the measurement floor; a fine-tuned CER below it is flagged.
- Whisper language is always forced, never auto-detected. CER/WER are corpus-level after our normaliser, with 95 % bootstrap confidence intervals over utterances (1,000 resamples, seed 1337).
- Speaker similarity (WavLM and ECAPA) is cosine similarity against the preset voice's anchor clip, which is itself base-model output; it is not directly comparable with Seed-TTS-eval's SIM.
- UTMOS (`utmos22_strong`) was trained on English speech, so it is reported as a relative base-vs-fine-tuned proxy with that caveat, not an absolute MOS.
- A native-speaker mini-MOS over the bundled preset voice is collected through blind rating kits (`ptl mos kit` / `ptl mos aggregate`) and reported separately in later releases.
- The quality gate (`ptl report --gate`) passes only if the fine-tuned system has lower corpus CER than the base in at least 6 of 8 languages and the mean relative CER change is at least −30 %.

## Serving and benchmarks

`ptl serve` starts the FastAPI server with `/healthz`, `/v1/voices`, `/v1/languages`, `POST /v1/tts` and `WS /v1/stream`. The server exposes preset voices only, accepts no audio input, and returns watermarked audio. `ptl say` streams one sentence over the WebSocket and prints `ttfa_ms`, `rtf` and `seconds`; `ptl bench` drives concurrent clients at the requested concurrency levels and writes `results/bench/<chip-slug>.json` with TTFA and RTF percentiles, errors, throughput and the streamed watermark detection rate.

### Voice-agent integrations

The Pipecat and LiveKit Agents plugins live under `integrations/` and speak the same `/v1/stream` protocol. Each has its own project environment (`integrations/pipecat` needs a different `soundfile` pin from the root project); the root `integrations` extra installs `livekit-plugins-polyglot`.

```bash
uv sync --frozen --extra mlx --extra integrations
uv run ptl serve --engine fake --port 8000 &
uv run pytest integrations/livekit -q
uv run --project integrations/pipecat python integrations/pipecat/examples/foundational.py --text-only-check
uv run --project integrations/pipecat pytest integrations/pipecat -q
```

### Loading adapters from the Hugging Face Hub

`ptl publish-adapters` uploads the trained adapters and tokenizer assets to `<hf-user>/polyglot-tts-lab-adapters` with the layout `<lang>/` (`meta.json`, `text_rows.safetensors`, `lora/…`), `tokenizer/…` and a generated `README.md` model card. `ptl eval` and `ptl serve` accept that Hub path directly through `--adapter` (append `@<revision>` to the language path to pin a snapshot); `ChatterboxSynth.from_config(adapter_dir="hf://…")` does the same in Python:

```bash
uv run ptl eval --lang pa --adapter hf://<hf-user>/polyglot-tts-lab-adapters/pa --out /tmp/pa.json
uv run ptl serve --adapter hf://<hf-user>/polyglot-tts-lab-adapters/pa --port 8000
```

`ptl say` works in two modes: without `--adapter` it is a client for an already-running server (adapters are selected server-side via `ptl serve --adapter`); with `ptl say --adapter <dir|hf://…>` it starts a one-shot local server using that adapter, synthesises the sentence and shuts the server down.

## Why no voice cloning

The demo and API accept no reference audio anywhere: there is no upload box, no voice-cloning input and no endpoint that takes audio. Outputs use the bundled preset voice from [voices/registry.yaml](voices/registry.yaml) and carry the Perth implicit watermark. This keeps the project usable with public data and without impersonating real people.

## Repository layout

```
configs/                 model, eval, site, language, training and scaling YAML
src/polyglot_tts/        Python package and `ptl` CLI
  data/                  FLEURS / Common Voice preparation, code-switch sets, leakage checks
  model/                 tokenizer extension, warm start, LoRA, loader, synthesis, export, dialogue
  train/                 precompute cache, trainer, smoke pipeline
  eval/                  ASR, CER/WER, speaker similarity, UTMOS, report, code-switch, watermark, scaling
  serve/                 FastAPI WebSocket server, client, benchmark
  site/                  Jinja2 static sample grid and optional Phase 2/3 sections
  mos/                   blind rating kits, statistics, aggregation
  publish/               Hugging Face Hub adapter upload and model card (`ptl publish-adapters`)
  cloud/                 Phase 3 cloud-GPU scaling runner (`ptl cloud plan|run`) with spend guard
  text/                  the single evaluation normaliser
integrations/            voice-agent plugins, each with its own project environment
  pipecat/               `pipecat-polyglot-tts` Pipecat 1.18 service and foundational example
  livekit/               `livekit-plugins-polyglot` LiveKit Agents 1.8 plugin and example agent
  conformance/           shared WebSocket protocol conformance suite
space/                   ZeroGPU Gradio demo (`app.py`, pinned requirements, tests, voice registry)
tests/                   pytest suite (fixtures, recorded ASR, fake synth)
docs/                    architecture notes and write-ups
data/eval/codeswitch/    committed draft code-switch sets (pending native review)
bench/                   benchmark sentences (FLEURS validation, CC-BY-4.0)
voices/                  preset voice registry
.github/workflows/       ci.yml (lint, test, integrations), attribution.yml, secrets.yml, pages.yml
```

`results/`, `site/audio/` and `assets/tokenizer/` hold committed outputs once the full training and evaluation runs have produced them. Local data, model caches, adapters and run artifacts live under `data/`, `artifacts/` and `.env` and are never committed.

## Limitations

- The base model is tuned with small per-language LoRA adapters and a tiny fraction of trainable text rows; it is not retrained from scratch.
- FLEURS has no speaker ids, so FLEURS-trained speakers may overlap across train and validation splits; speaker-disjoint splits apply only to Common Voice languages.
- FLEURS-trained languages are evaluated in-domain; compare them with the Common Voice languages accordingly.
- The MOS is a small mini-MOS with a handful of native raters per language; it ships as a later patch (`v1.0.x`) and does not gate the first release.
- The live sample grid and adapters are hosted on GitHub Pages and the Hugging Face Hub; live serving is local-only, there is no always-on public API server.

## How AI tools were used

<!-- Written by Moksh. -->

## Licence

[MIT](LICENSE). The base model is MIT; adapters are released under MIT with a model card crediting the training data sources and licences.
