# Architecture — Polyglot TTS Lab

## 1. System overview

Five components behind four frozen contracts:

```
FLEURS parquet ─┐                                   ┌─> results/eval/*.json ─> REPORT.md ─┐
CV v27 archive ─┴─> [A data] ─> manifests ─> [B train] ─> adapters ─> [B synth] ─┬─> [C eval]   ├─> [E site] ─> GitHub Pages
                                                                                  └─> [D serve] ─> results/bench/*.json ─┘
contracts: types.py (Synthesizer, StreamingSynthesizer, Audio, SynthRequest/Result) · schemas.py (manifest/eval/bench/MOS JSON)
           config.py (YAML models) · text/normalize.py (the one eval normaliser) · audio.py · errors.py · fakes.py
```

C, D and E depend only on `Synthesizer`/`StreamingSynthesizer`, so they are built and unit-tested against `FakeSynthesizer` and never wait for B.

## 2. Key decisions (each weighed against at least one real alternative)

### 2.1 Base model — Chatterbox-Multilingual V3 (MIT)
- Alternatives: F5-TTS (code MIT, weights CC-BY-NC, full fine-tune only, MPS training undocumented); VibeVoice-Realtime-0.5B (TTS code withdrawn by Microsoft 2025-09, no TTS fine-tuning code).
- Chosen: Chatterbox MTL V3 at `ResembleAI/chatterbox@5bb1f6ee…`. MIT weights, 23 languages, MPS listed upstream, and a public LoRA + tokenizer-extension recipe for new languages.

### 2.2 Adding a language — shared extended tokenizer, per-language LoRA + per-language new rows
- Alternatives: (a) full fine-tune per language (too slow on MPS, 2 GB per language); (b) one multilingual adapter for all 8 (couples languages, breaks "add a ninth language with one YAML"); (c) per-language LoRA + new rows (chosen).
- One extended grapheme tokenizer (`assets/tokenizer/mtl_extended.json`) holds all new graphemes and 8 language tokens; original ids unchanged. Each adapter = peft LoRA on `t3.tfmr` + `text_rows.safetensors` (rows for that language's new ids in `text_emb` and `text_head`).
- Urdu and Persian share new Perso-Arabic letters, so rows conflict across adapters: activation always overwrites the rows for the target language's ids from its adapter and restores pristine rows for all other new ids (`test_switching_languages_restores_rows`).
- Warm start: `unicode_offset` (Gurmukhi/Tamil/Bengali → Devanagari at the same block offset), explicit tables for Perso-Arabic/Cyrillic/Latin-diacritic letters, language tokens from the proxy language token, mean-row fallback with a warning.
- Trainability: original rows frozen by a gradient mask registered on the parameter object that the optimizer actually holds (built after resizing); verified bit-exact by `test_original_rows_unchanged_after_steps`.

### 2.3 The "base" condition
- `system="base"` = unmodified weights, **original** tokenizer, proxy-language token, raw NFC text (graphemes unknown to the base map to its UNK id), adapters disabled (`disable_adapter()` context). `system="ft"` = extended tokenizer, target language token, adapter active, language rows loaded. Both share text, voice, seed (`int(sha256(utt_id)[:8],16) % 2**31`) and sampling parameters.

### 2.4 Inference engine — one model, adapter swap per request, single worker thread
- Alternatives: (a) merge each adapter into its own model copy (8 × ~2.6 GB, too much for 32 GB of shared memory); (b) a process per language (same memory problem); (c) async model calls in the event loop or a thread pool (MPS is not thread-safe); (d) one model, all 8 LoRA adapters loaded as named peft adapters, rows swapped on activation, one dedicated worker thread fed by a bounded `asyncio.Queue(32)` (chosen).
- The worker owns the model; adapter activation and row writes happen only there. Queue full → WS error `busy` / HTTP 503. Per-connection: one active request.

### 2.5 Streaming — incremental T3 decoding, chunked S3Gen vocoding with left context
- Alternatives: (a) generate all tokens then vocode once (TTFA = full generation time); (b) re-vocode the whole prefix every chunk (quadratic cost); (c) vocode chunks with left context and a 20 ms crossfade (chosen, FR-1.21).
- First chunk after 25 speech tokens (1.0 s), then every 50 tokens. Perth watermark applied per chunk; float32 internally, int16 little-endian on the wire. `cancel` stops decoding at the next token boundary and frees the worker.
- Gate before any latency tuning: CPU tests for length (±2 % of offline) and boundary jumps (≤ 0.2 beyond offline).

### 2.6 Evaluation — generate then score, two phases
- Alternatives: (a) interleave synthesis and scoring per utterance (needs Chatterbox ≈ 4 GB and Whisper-large-v3 ≈ 3 GB resident together, plus WavLM/ECAPA/UTMOS); (b) phase 1 synthesise all base/ft audio to `artifacts/eval_audio/<lang>/<system>/<utt_id>.wav`, unload, phase 2 score (chosen). Resumable and keeps peak memory low on a shared machine.
- ASR: `mlx-whisper` large-v3 on the Apple GPU, language forced to the Whisper code; `faster-whisper` CPU fallback; `recorded` backend in CI. All scorer inputs resampled 24 kHz → 16 kHz with `torchaudio.functional.resample`; every scorer asserts 16 kHz (`SampleRateError`).
- CER/WER: corpus-level (total edits ÷ total reference characters/words) over `normalize_for_eval` outputs, via jiwer on lists. 95 % CI by bootstrap over utterances (1,000 resamples, seed 1337) recomputing corpus CER. GT row = Whisper on real FLEURS audio (the floor); ft CER below GT CER is flagged.
- Gate (`ptl report --gate`): `improved` = languages with ft corpus CER < base corpus CER; `mean_cer_rel_change` = (mean over 8 languages of ft CER − mean of base CER) ÷ mean of base CER. Pass iff improved ≥ 6 and change ≤ −30 %. Thresholds are never changed without the human.

### 2.7 Training data source per language
- Alternatives: Common Voice everywhere (CV pa-IN too small; ta/bn/ur/fa archives 6–27 GB, over the 5 GB limit) vs FLEURS train everywhere (in-domain with the eval set, flatters results) vs per-language choice (chosen). FLEURS train for pa, ta, bn, ur, fa, vi, ro; CV v27.0 for uk. The report labels each language's source so in-domain gains are visible.
- Leakage: `ptl data leakage-check` (no eval `text_norm` in train/val; no `utt_id` across splits) runs on real manifests before any eval is committed.

### 2.8 Training loop
- Precompute S3 speech tokens (25 Hz), voice-encoder embeddings and conditioning prompts (≤ 150 tokens, from a different clip of the same speaker when possible) into `data/cache/<code>/*.npz` with a manifest hash; stale caches rebuild.
- FLEURS ships no speaker ids, so every FLEURS clip is its own speaker: its conditioning prompt comes from the same clip, and the speaker-disjoint val split and the 10 % per-speaker cap apply only to Common Voice languages. FLEURS speakers may overlap across splits, which the report notes.
- Alternatives: on-the-fly tokenisation (S3 tokenizer cost every epoch, and keeps S3Gen-side modules resident) vs precompute (chosen).
- fp32 on MPS by default; bf16 autocast is implemented as a config option and adopted only after a longer fp32-vs-bf16 comparison at the start of training matches validation loss. `max_steps` is provisionally set from the spike's it/s to fit ≤ 3 h (target 2,000–4,000 at batch 8); the final value comes from the idle-machine re-measure (cap 4,000). Resumable with optimizer, scheduler and RNG state. Best-by-val-loss checkpoint becomes the adapter.

### 2.9 Demo and hosting
- Alternatives: Gradio Space (creating CPU Spaces now needs PRO; ZeroGPU optional in Phase 2) vs static GitHub Pages grid (chosen): committed MP3s (≈ 15 MB), offline deterministic build, free.

### 2.10 Safety posture
- Preset voices only (`voices/registry.yaml`); no endpoint, CLI flag or page accepts audio input (`test_no_audio_input_surface`). Perth watermark on all outputs; streamed detection rate reported; AudioSeal 0.2.1 (MIT) is compared against Perth in the watermark robustness study. Common Voice audio never re-hosted.

## 3. Resource plan on the Apple M5 (10-core GPU, 32 GB unified memory, shared with development and CI)
- One heavy job at a time (training ≈ 1–3 h/lang, eval ≈ 20–25 min/lang, bench on an idle machine). Real-model tests (`-m model`) are capped at two concurrent processes. CI never loads real weights and runs with `HF_HUB_OFFLINE=1`: lint and the unit tests run on Linux with the CPU build of PyTorch, and an Apple-silicon runner covers the Core ML export and Apple GPU tests.
- Disk: ≤ 5 GB data; ≈ 8 GB HF cache; raw downloads deleted after subsetting.

## 4. Frozen contracts
Frozen after the foundation; changes go through one dedicated PR merged before dependants continue.
- `types.py`: `Audio`, `SynthRequest`, `SynthResult`, `Synthesizer`, `StreamingSynthesizer`, `System`.
- `schemas.py`: `ManifestRow`, `EvalItem`, `EvalSummary`, `BenchReport`, `MosResult` (+ MOS kit/rating models).
- `config.py`: `LANGUAGES`, `ModelConfig`, `LanguageConfig`, `TrainConfig`, `EvalConfig`, `SiteConfig` + loaders.
- `errors.py`: `PolyglotTTSError` and `UnknownVoiceError`, `UnsupportedLanguageError`, `TextTooLongError`, `SampleRateError`.
- `text/normalize.py`: `normalize_for_eval(text, lang)`; `audio.py`: `resample`, `load_audio`, `save_wav`, `save_mp3`; `fakes.py`: deterministic `FakeSynthesizer`.
- On-disk formats: manifest rows, eval items, eval summary, bench report, MOS kit/key/ratings/result JSON, adapter directory, recorded-ASR fixtures, and the `/v1/stream` WebSocket protocol.

## 5. MPS spike results

The target machine reports itself as `Apple M5` via `sysctl -n machdep.cpu.brand_string`, and `system_profiler SPDisplaysDataType` reports `Chipset Model: Apple M5` with `Total Number of Cores: 10` (GPU). Chip strings are always read at runtime, never hard-coded.

Measured 2026-10-15 on the target machine (MacBook Pro, Apple M5 (10-core GPU), 32 GB, macOS 27.0.1, Python 3.12.13, `torch==2.6.0`, MPS), in a scratch environment outside the repo with `chatterbox-tts==0.1.7`, `peft==0.21.2` and the model pinned at revision `5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18`. The V3 weights were loaded with the sequence of upstream `from_local(t3_model="v3")`: `ve.pt` → `t3_mtl23ls_v3.safetensors` → `s3gen.pt` → `grapheme_mtl_merged_expanded_v1.json` → `conds.pt`, with the `torch.load` `map_location` patch from `example_for_mac.py`.

These numbers are lower bounds: they come from a single run made while the machine was under heavy concurrent load (other builds and interactive use). Throughput and the training step budget are re-measured on an idle machine before training starts, and the serving targets are judged only on idle-machine benchmarks.

| measurement | result |
|---|---|
| Model load on MPS (V3, default voice) | 7.8 s |
| One Hindi sentence | 7.2 s wall for 2.52 s of audio (63 speech tokens), RTF ≈ 2.9 — a cold, loaded measurement, not a serving benchmark |
| Tokenizer resize | vocab 2454 → 2459; new ids `2454…2458`; original `text_emb` and `text_head` rows bit-equal after the resize |
| LoRA on `t3.tfmr` (r 32, α 64, dropout 0.05, q/k/v/o) | 40,476,672 trainable / 543,863,808 total (7.4 %) |
| 10 steps fp32, batch 8 | 0.301 it/s (3.1–3.4 s/step after a 5.4 s first step); loss 10.75 → 5.22 |
| Peak memory, fp32 batch 8 | MPS active 4.16 GB; process RSS 9.38 GB; MPS driver allocation (incl. cache) 18.2 GB |
| 10 steps bf16 autocast, batch 8 | finite and stable; 0.436 it/s (≈ 1.4× faster than fp32) |
| Ops that fell back to CPU with `PYTORCH_ENABLE_MPS_FALLBACK=1` | none observed |
| `ChatterboxMultilingualTTS.generate()` with an unknown language id | `ValueError: Unsupported language_id 'pa'. Supported languages: ar, da, …` (23 languages) |

Findings:

- **`T3` is not a `PreTrainedModel`** (it is a plain `nn.Module`), so `get_peft_model` cannot wrap it; LoRA is injected with `inject_adapter_in_model` directly on the `LlamaModel` at `t3.tfmr`. peft reports 40.5 M trainable parameters for r 32 on q/k/v/o.
- **The `torch.load` `map_location` patch is required and works.** Deserialising `s3gen.pt` directly onto MPS through the patched default took 7.0 s and avoided the CUDA-saved-checkpoint failure mode.
- **`generate()` rejects unknown language ids by design**: any id outside the 23 supported languages raises `ValueError` before generation. The project's synthesizer therefore tokenises and calls T3/S3Gen itself instead of going through `generate()`.
- **Upstream `T3.loss` has a shape bug.** `forward()` returns `text_logits` as `(B, len_text, vocab)` and `speech_logits` as `(B, len_speech, vocab)`, but `loss()` passes them straight to `F.cross_entropy`, which treats dim 1 as the class dimension and raises `RuntimeError: Expected target size [B, vocab], got [B, len_text]`. The bug is present in `chatterbox-tts==0.1.7` and in the upstream `master` at the time of the spike. The training loop must transpose the logits (or flatten them) before the cross-entropy.
- **`T3Cond` is mutated in place by `prepare_conditioning`** (it caches `cond_prompt_speech_emb`). Reusing one instance across steps raises `Trying to backward through the graph a second time`; every step needs a fresh `T3Cond`.
- **`perth` needs `pkg_resources`** at import time; a modern `setuptools` (≥ 81) no longer ships it, so the project pins `setuptools<81` in `pyproject.toml`. Without the pin, `perth.PerthImplicitWatermarker` imports as `None` and no output is watermarked.
- **bf16 verdict:** autocast over the loss computes finite, monotone losses with no NaNs and is ≈ 1.4× faster over 10 steps; fp32 remains the training default, and bf16 is adopted only after a longer fp32-vs-bf16 comparison (≥ 200 steps with matched validation loss) on an idle machine.
- **Provisional `max_steps` at batch 8:** 0.301 it/s × 3 h (10,800 s) = 3,250 steps; with a 10 % margin for checkpointing and validation, **2,925 steps**. This sits inside the 2,000–4,000 target band, but the value is provisional: the final budget comes from the idle-machine re-measure (cap 4,000). At batch 4 the same budget roughly doubles the epoch count at the cost of more wall time per sample.

## 6. Adapter publishing and Hub loading

`ptl publish-adapters` publishes trained adapters and tokenizer assets to `<hf-user>/polyglot-tts-lab-adapters` (MIT, preset voices only, Perth-watermarked outputs). The repository layout is `<lang>/` mirroring `artifacts/adapters/<lang>/` (`meta.json`, `text_rows.safetensors`, `lora/adapter_config.json`, `lora/adapter_model.safetensors`), `tokenizer/` mirroring `assets/tokenizer/` (`mtl_extended.json`, `added_tokens.json`), and a generated `README.md` model card with the base model revision, data sources and licences, evaluation table and load instructions. It signs in with `HF_TOKEN`, or else the login saved by `hf auth login`; without `--repo-id` or `HF_USER` the repository goes under that account.

`hf://<user>/<repo>/<lang>[@<revision>]` (and `repo@rev/lang`) resolves through `polyglot_tts.model.adapters.resolve_adapter_source`, which downloads only `<lang>/**` and `tokenizer/**` with `huggingface_hub.snapshot_download` and loads the snapshot like a local adapter root. `ptl eval` and `ptl serve` accept `--adapter`; `ChatterboxSynth.from_config(adapter_dir="hf://…")` loads the same source in Python. `ptl say` without `--adapter` is a client for an already-running server (adapters are selected server-side via `ptl serve --adapter`); with `ptl say --adapter <dir|hf://…>` it starts a one-shot local server using that adapter for the single synthesis request.
