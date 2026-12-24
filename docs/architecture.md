# Architecture — Polyglot TTS Lab

How the system fits together today. Deeper pages: [evaluation](eval-rigour.md), [latency](latency.md), [scaling study](scaling.md), [dialogue](dialogue.md), [voice-agent integrations](integrations.md), and the [training settings](evidence/training-configs/README.md) behind the current adapters. Current numbers are in [`results/REPORT.md`](../results/REPORT.md).

## 1. System overview

```
FLEURS ────────┐                                               ┌─> evaluation ─> results/eval ──┐
Common Voice ──┴─> data ─> manifests ─> training ─> adapters ─> synthesis ─┤                    ├─> report ─> static site
                                                                           └─> serving ─> results/bench ─┘
```

Everything is one Python package, `src/polyglot_tts/`, with one command, `ptl`. Each part has its own sub-package and its own `cli.py`; `cli.py` at the top mounts them.

| Part | Package | What it does |
|---|---|---|
| Data | `data` | Fetches the FLEURS test subsets, builds train and val manifests from FLEURS or Common Voice, checks for leakage, imports reviewed code-switch sentences |
| Model and synthesis | `model` | Loads the base model, extends the tokenizer, warm-starts new rows, applies adapters, generates and vocodes speech (also in batches), exports the vocoder |
| Training | `train` | Precomputes speech tokens and conditioning, trains one adapter per language; `ptl smoke` runs the whole pipeline on the fixtures |
| Evaluation | `eval` | Synthesises, transcribes and scores; renders the report and the quality gate |
| Serving | `serve` | HTTP and WebSocket server, streaming client, benchmark |
| Site and listening tests | `site`, `mos` | Static sample grid; blind rating kits and their aggregation |
| Publishing | `publish` | Uploads adapters, tokenizer and model card to the Hugging Face Hub |
| Scaling study | `scale`, `cloud` | Runs one training budget at a time, locally, on Colab or on a cloud GPU |
| Shared | `types.py`, `schemas.py`, `config.py`, `errors.py`, `audio.py`, `fakes.py`, `text/` | The shapes in §4 |

Evaluation, serving and the site depend only on the `Synthesizer` / `StreamingSynthesizer` protocols, so they are tested against `FakeSynthesizer` without any weights. `tests/fixtures/` holds a few licensed FLEURS clips, recorded transcripts and synthetic results, so the default tests need no network and no downloads.

## 2. Key decisions (each weighed against at least one real alternative)

### 2.1 Base model — Chatterbox-Multilingual V3 (MIT)
- Alternatives: F5-TTS (code MIT, weights CC-BY-NC, full fine-tune only, MPS training undocumented); VibeVoice-Realtime-0.5B (TTS code withdrawn by Microsoft 2025-09, no TTS fine-tuning code).
- Chosen: Chatterbox MTL V3 at `ResembleAI/chatterbox@5bb1f6ee…`. MIT weights, 23 languages, MPS listed upstream, and a public LoRA + tokenizer-extension recipe for new languages. The pinned revision and file list are in [`configs/model.yaml`](../configs/model.yaml). `chatterbox-tts==0.1.7` hard-codes the V2 weights, so the project's loader follows the upstream V3 loading sequence itself.

### 2.2 Adding a language — shared extended tokenizer, per-language LoRA + per-language new rows
- Alternatives: (a) full fine-tune per language (too slow on MPS, 2 GB per language); (b) one multilingual adapter for all 8 (couples languages, breaks "add a ninth language with one YAML"); (c) per-language LoRA + new rows (chosen).
- One extended grapheme tokenizer (`assets/tokenizer/mtl_extended.json`) holds all new graphemes and 8 language tokens; original ids unchanged. Each adapter = peft LoRA on `t3.tfmr` + `text_rows.safetensors` (rows for that language's new ids in `text_emb` and `text_head`).
- When `spell_out_numbers` is on (it is off by default), text goes through [`text/numbers.py`](../src/polyglot_tts/text/numbers.py) before the tokenizer, which writes numbers as words with [Unicode's CLDR rules](../src/polyglot_tts/text/cldr/README.md).
- Urdu and Persian share new Perso-Arabic letters, so rows conflict across adapters: activation always overwrites the rows for the target language's ids from its adapter and restores pristine rows for all other new ids (`test_switching_languages_restores_rows`).
- Warm start: `unicode_offset` (Gurmukhi/Tamil/Bengali → Devanagari at the same block offset), explicit tables for Perso-Arabic/Cyrillic/Latin-diacritic letters, language tokens from the proxy language token, mean-row fallback with a warning.
- Trainability: original rows frozen by a gradient mask registered on the parameter object that the optimizer actually holds (built after resizing); verified bit-exact by `test_original_rows_unchanged_after_steps`. Weight decay is 0, because AdamW's decoupled decay would move the masked rows.

### 2.3 The "base" condition
- `system="base"` = unmodified weights, **original** tokenizer, proxy-language token (graphemes unknown to the base map to its UNK id), adapters disabled. `system="ft"` = extended tokenizer, target language token, adapter active, language rows loaded. Both share text, voice, seed (`int(sha256(utt_id)[:8],16) % 2**31`) and sampling parameters.
- A missing adapter is an error, never a silent fall back to base.

### 2.4 Inference engine — one model, adapter swap per request, single worker thread
- Alternatives: (a) merge each adapter into its own model copy (8 × ~2.6 GB, too much for 32 GB of shared memory); (b) a process per language (same memory problem); (c) async model calls in the event loop or a thread pool (MPS is not thread-safe); (d) one model, all 8 LoRA adapters loaded as named peft adapters, rows swapped on activation, one dedicated worker thread fed by a bounded queue of 32 (chosen).
- The worker owns the model; adapter activation and row writes happen only there. Queue full → WebSocket error `busy` / HTTP 503. One active request per connection.
- `ptl serve --batching N` (1 to 4) advances several requests in one T3 forward. A batch holds one language and one system only, because there is one active adapter and row set. Details in [latency.md](latency.md).

### 2.5 Streaming — incremental T3 decoding, chunked S3Gen vocoding with left context
- Alternatives: (a) generate all tokens then vocode once (first sound waits for the whole clip); (b) re-vocode the whole prefix every chunk (quadratic cost); (c) vocode chunks with left context and a 20 ms crossfade (chosen).
- First chunk after 25 speech tokens (1.0 s of audio), then every 50 tokens. Perth watermark applied per chunk; float32 internally, int16 little-endian on the wire. `cancel` stops the request and frees the worker after at most one more chunk of work.
- The vocoder runs in PyTorch by default; `ptl model export` and `--vocoder coreml|onnx` switch it to an exported one.
- Where a clip ends: speech stops when a sound repeats three times in a row; the upstream alignment analyser stops at two, which cut sentences short. `--repetition-stop` changes that rule for `ptl serve` and `ptl eval` (2 is the upstream rule), and each evaluation summary records the rule it used.

### 2.6 Evaluation — generate then score, two phases
- Alternatives: (a) interleave synthesis and scoring per utterance (needs Chatterbox ≈ 4 GB and Whisper-large-v3 ≈ 3 GB resident together, plus WavLM/ECAPA/UTMOS); (b) phase 1 synthesise all base/ft audio to `artifacts/eval_audio/<lang>/<system>/<utt_id>.wav`, unload, phase 2 score (chosen). Resumable and keeps peak memory low.
- Recogniser: Whisper large-v3 with the language forced. `mlx` on the Mac, `faster-whisper-cuda` on Colab (never mixed in one comparison), `faster-whisper` on a CPU, `recorded` transcripts in tests. All scorer inputs are resampled 24 kHz → 16 kHz and every scorer checks the rate.
- CER/WER: corpus-level (total edits ÷ total reference characters or words) over `normalize_for_eval` outputs, via jiwer. 95 % CI by bootstrap over utterances (1,000 resamples, seed 1337). The GT row is Whisper on real FLEURS audio (the floor); an ft CER below the GT CER is flagged.
- Gate (`ptl report --gate`): `improved` = languages with ft corpus CER < base corpus CER; `mean_cer_rel_change` = (mean over 8 languages of ft CER − mean of base CER) ÷ mean of base CER. Pass iff improved ≥ 6 and change ≤ −30 %.
- Other sets: `--set full` (the whole FLEURS test split), `--set codeswitch` (mixed-language sentences), `--seeds N`, dialogue speaker consistency and the watermark robustness study. See [eval-rigour.md](eval-rigour.md).

### 2.7 Training data source per language
- Alternatives: Common Voice everywhere (CV pa-IN too small; ta/bn/ur/fa archives 6–27 GB, over the 5 GB limit) vs FLEURS train everywhere (in-domain with the eval set, flatters results) vs per-language choice (chosen). FLEURS train for pa, ta, bn, ur, fa, vi, ro; Common Voice v27.0 for uk; at most 3 hours each. The report labels each language's source so in-domain gains are visible.
- Leakage: `ptl data leakage-check` (no eval `text_norm` in train or val; no `utt_id` across splits) runs on the real manifests before an evaluation is committed.

### 2.8 Training loop
- Alternatives: tokenise audio on the fly (S3 tokenizer cost every epoch, and keeps S3Gen-side modules resident) vs precompute (chosen): S3 speech tokens (25 Hz), voice-encoder embeddings and conditioning prompts (≤ 150 tokens, from a different clip of the same speaker when there is one) go to `data/cache/<code>/`, with a manifest hash so stale caches rebuild.
- FLEURS ships no speaker ids, so every FLEURS clip is its own speaker: its conditioning prompt comes from the same clip, and the speaker-disjoint val split and the 10 % per-speaker cap apply only to Common Voice.
- fp32 on MPS. bf16 is a config option; it was 1.44× faster but its validation loss was 2.28 % worse, over the 2 % limit set for adopting it.
- Early stopping on validation loss; the best adapter is kept, with `meta.json`. Checkpoints carry optimizer, scheduler and RNG state, so a run resumes. The exact settings of the current adapters are in [evidence/training-configs](evidence/training-configs/README.md).

### 2.9 Demo and hosting
- Alternatives: Gradio Space vs static GitHub Pages grid. The grid is the demo that is always up: committed MP3s, offline deterministic build, free. `space/` holds a ZeroGPU Gradio app for a live demo.

### 2.10 Safety posture
- Preset voices only (`voices/registry.yaml`); no endpoint, CLI flag or page accepts audio input (`test_no_audio_input_surface`). Perth watermark on all outputs; the benchmark reports how often it is detected in streamed audio. AudioSeal (MIT) is compared against Perth by `ptl watermark-study`. Common Voice audio is never re-hosted.
- The server binds to `127.0.0.1` by default; on a loopback address it rejects other `Host` headers, and the WebSocket rejects non-local browser origins. Request bodies, text length and the queue are bounded, and idle connections are closed.
- Cloud runs spend nothing without `--confirm-spend` and an approved budget ([scaling.md](scaling.md)).

## 3. Where things run
- Real weights run on one Apple M5 (10-core GPU, 32 GB unified memory), one heavy job at a time. The chip and core count are read at runtime (`ptl doctor`, `/healthz`), never hard-coded.
- The scaling study's extra points run on a CUDA GPU through [the Colab notebook](../notebooks/colab_runner.ipynb).
- CI never loads real weights and runs with `HF_HUB_OFFLINE=1`: lint and the unit tests run on Linux with the CPU build of PyTorch, and an Apple-silicon runner covers the Core ML export and Apple GPU tests.
- `data/`, `artifacts/` (adapters, runs, audio, exports) and model caches are local and ignored by git. `results/` and `assets/tokenizer/` are committed.

## 4. Shared shapes
Several parts read these, so they are only ever added to, never renamed or changed in meaning. A new field in a saved result needs a default, so old files still load.
- `types.py`: `Audio`, `SynthRequest`, `SynthResult`, `Synthesizer`, `StreamingSynthesizer`, `System`.
- `schemas.py`: `ManifestRow`, `EvalItem`, `EvalSummary`, `BenchReport`, `MosResult` (+ MOS kit and rating models). Unknown keys are rejected.
- `config.py`: `LANGUAGES`, `ModelConfig`, `LanguageConfig`, `TrainConfig`, `EvalConfig`, `SiteConfig` and their loaders.
- `errors.py`: `PolyglotTTSError` and `UnknownVoiceError`, `UnsupportedLanguageError`, `TextTooLongError`, `SampleRateError`.
- `text/normalize.py`: `normalize_for_eval(text, lang)`; `audio.py`: `resample`, `load_audio`, `save_wav`, `save_mp3`; `fakes.py`: deterministic `FakeSynthesizer`.
- On-disk formats: manifest rows, eval items, eval summary, bench report, MOS kit, key, ratings and result JSON, adapter directory, recorded-ASR fixtures, and the `/v1/stream` WebSocket protocol.

## 5. Upstream behaviour the code works around
- **`T3` is not a `PreTrainedModel`** (it is a plain `nn.Module`), so `get_peft_model` cannot wrap it; LoRA is injected with `inject_adapter_in_model` directly on the `LlamaModel` at `t3.tfmr`.
- **Checkpoints saved on CUDA** need a `torch.load` `map_location` patch to load on MPS.
- **`ChatterboxMultilingualTTS.generate()` rejects unknown language ids** (anything outside its 23), so the project tokenises and calls T3 and S3Gen itself.
- **`T3.loss` has a shape bug** in `chatterbox-tts==0.1.7`: it passes `(B, length, vocab)` logits to `F.cross_entropy`, which expects the class dimension second. The trainer computes the loss itself.
- **`T3Cond` is mutated in place** by `prepare_conditioning`, so every training step builds a fresh one.
- **`perth` needs `pkg_resources`**, which `setuptools` 81 and later no longer ship. Without the `setuptools<81` pin, `perth.PerthImplicitWatermarker` imports as `None` and output would not be watermarked.

## 6. Adapter publishing and Hub loading

`ptl publish-adapters` publishes trained adapters and tokenizer assets to `<hf-user>/polyglot-tts-lab-adapters` (MIT, preset voices only, Perth-watermarked outputs). The repository layout is `<lang>/` mirroring `artifacts/adapters/<lang>/` (`meta.json`, `text_rows.safetensors`, `lora/adapter_config.json`, `lora/adapter_model.safetensors`), `tokenizer/` mirroring `assets/tokenizer/` (`mtl_extended.json`, `added_tokens.json`), a `LICENSE` with this project's MIT notice and the base model's, and a generated `README.md` model card with the base model revision, data sources, licences and credits, evaluation table and load instructions. It signs in with `HF_TOKEN`, or else the login saved by `hf auth login`; without `--repo-id` or `HF_USER` the repository goes under that account. `--dry-run` writes the card, licence and upload plan without uploading, and refuses the same missing adapters or tokenizer files as a real run.

`hf://<user>/<repo>/<lang>[@<revision>]` (and `repo@rev/lang`) resolves through `polyglot_tts.model.adapters.resolve_adapter_source`, which downloads only `<lang>/**` and `tokenizer/**` with `huggingface_hub.snapshot_download` and loads the snapshot like a local adapter root. `ptl eval` and `ptl serve` accept `--adapter`; `ChatterboxSynth.from_config(adapter_dir="hf://…")` loads the same source in Python. `ptl say` without `--adapter` is a client for an already-running server (adapters are selected server-side via `ptl serve --adapter`); with `ptl say --adapter <dir|hf://…>` it starts a one-shot local server using that adapter for the single synthesis request.
