# Latency engineering: design and constraints

This document tracks the Phase 2 latency work: the Core ML / ONNX vocoder
exports, micro-batching, and the streaming first-chunk audit. Numbers from
real weights live in `results/bench/` and are cited here once measured.

## Batched T3 decoding (FR-2.7)

`polyglot_tts.model.batch.BatchedDecoder` advances up to `MAX_BATCH_SIZE = 4`
independent requests with one T3 forward per decoding step.

### Why a batch is restricted to one language and one system

The synthesizer keeps one active LoRA adapter and one text-row table at a
time, and `system="base"` vs `system="ft"` use different tokenizers, text
embeddings and rows (the base path also deactivates every adapter). A T3
forward can therefore only run with a single `(language, system)` adapter/row
configuration. `BatchedDecoder` validates every request and raises
`MixedBatchError` for a mixed-language or mixed-system batch instead of
silently decoding with the wrong weights.

### Layout and equivalence rules

- **Prefill**: each request builds its own conditioning, text tokens and CFG
  pair exactly as the single-request path does, then its sequence is
  right-padded to the longest request in the batch. A 2-D attention mask hides
  the padding keys.
- **Decode steps**: the KV cache is a single `DynamicCache` with `2 * N` rows
  (conditional and unconditional row per request). Cache positions grow
  together from the padded prefill length, while each request's RoPE
  `position_ids` are its own unpadded `prefill_len + step` and its attention
  mask exposes only its own prefix plus the decode slots. Padding slots stay
  masked out.
- **RNG and sampling**: every request owns a `torch.Generator` seeded from
  `SynthRequest.seed`. CFG weighting, the alignment analyzer, repetition
  penalty, temperature, min-p, top-p, softmax and multinomial sampling run per
  request in the same order as the single-request loop, so the sampled tokens
  match running each request alone with the same seed, including when requests
  use different text lengths, seeds, temperatures or CFG weights.
- **Alignment analysis**: on multilingual T3 every request gets its own
  hook-free `AlignmentStreamAnalyzer` state. The batched forward runs with
  eager attention and `output_attentions=True`; the tokens for each request's
  conditional row at the upstream layer/head pairs are copied into that
  request's analyzer, sliced to its valid prefix for prefill. This replaces
  the hooks that the single-request path installs on the shared backbone.
- **Early finish and cancel**: a request that hits the stop token or
  `max_new_tokens` is marked finished and its rows become zero dummy rows in
  later forwards; it still occupies a cache row (static batch membership) but
  cannot affect the other rows. `cancel(index)` does the same for a cancelled
  request.
- **Batch of one**: delegates to the existing single-request decode generator,
  so it is bit-identical to the current streaming path. For batches of two or
  more, padding changes floating-point reduction order slightly (around
  1e-7 in the tiny-model checks); the discrete token streams are identical
  under the tested seeds and sampling parameters.

### Backbone state and cleanup

The shared backbone's forward hooks (including the transformers
output-capturing hooks), the output-capturing marker and the attention config
are snapshotted with `model.attention.restore_attention_state` on the first
step and restored by `close()`, `decode_all()` completion, cancellation of the
last request, or an exception during a forward.

### Constraints and next steps

- The batch membership is fixed at construction: a new request waits for the
  next batch (the micro-batching worker in `serve/` handles the queue and
  fairness across languages).
- One extra cache row pair per finished request remains in the forward until
  the whole batch drains; acceptable for ≤ 4 requests and avoids reindexing the
  cache mid-flight.
- Unit tests run on the tiny CPU model; real-weight MPS TTFA/RTF measurements
  belong to the GPU benchmark tasks and are recorded in `results/bench/`.
- `docs/latency.md` will gain the ONNX export notes and the streaming
  first-chunk profile table as those tasks land.

## Micro-batching worker (FR-2.7)

`Engine(synthesizer, batching=N)` with `ptl serve --batching N` (1 to 4)
groups queued streaming requests. The worker thread uses a thread-safe bounded
FIFO job queue with the same queue depth and `busy` semantics as before. The
oldest queued request anchors a batch; the worker scans the queue in FIFO
order and takes up to `N - 1` later requests with the same
`(language, system)` and chunk schedule, leaving incompatible requests in
place. The next batch always starts from the oldest remaining request, so
other languages cannot be starved. Requests are never delayed to fill a batch:
batching only combines requests already queued when the anchor is picked.

- The batch runs through `ChatterboxSynth.start_batch(...)`, which wraps
  `BatchedDecoder` and one `StreamEmitter` per request. `StreamEmitter` is the
  chunk emission logic shared with `ChatterboxStream`: first chunk after 25
  tokens, then every 50, 25 tokens of left context, 20 ms crossfade and
  per-chunk watermark. Each request's chunk sizes and concatenated audio match
  the single-request stream.
- The worker advances the session one decoding step at a time, posts each
  request's chunks independently to its own job queue, and reports the usual
  per-job TTFA/RTF/audio statistics on completion.
- Cancelling a job or losing its client calls `session.cancel(index)`; its
  rows become dummy rows in the batch and the remaining requests continue with
  unchanged output. If batch construction fails, the worker falls back to the
  single-request path per job so validation/adapter errors stay per request.
- `serve/batch_fake.py` provides `BatchingFakeSynthesizer` (the frozen
  `fakes.py` is untouched) with the same deterministic tones and chunk sizes as
  `FakeSynthesizer`, used by serving tests to exercise batching,
  cancel-one-of-batch, fairness and bounded-queue semantics.
- `--batching` values outside 1 to 4 are rejected; `/healthz` reports the
  configured batching. Mixed-language and mixed-system batches are refused by
  both the scheduler and `BatchedDecoder`.

## Vocoder export (FR-2.6)

### Export boundary and artifacts

`ptl model export --target coreml --out artifacts/export/` exports the S3Gen
vocoder as one Core ML model per precision and token length under
`artifacts/export/coreml/<precision>/tokens-<N>.mlpackage`, with
`artifacts/export/coreml/manifest.json` listing each model's input names,
dtypes, kinds and shapes plus its output shape. Default token lengths are 25
(the first streaming chunk) and 75 (later chunks with 25 tokens of left
context); both `fp32` and `fp16` are exported. Requests whose token length has
no exported model fall back to the torch vocoder in serving.

`S3GenExportVocoder` wraps the upstream S3Gen flow and HiFiGAN modules for one
preset voice's conditioning. Upstream inference is stochastic and its HiFiGAN
STFT/ISTFT uses complex ops that the Core ML frontend cannot convert, so the
export adapter:

- takes the random draws as explicit inputs: `flow_noise` (CFM noise),
  `phase` (SineGen harmonic phases; harmonic 0 is forced to zero inside the
  graph as upstream does) and `sine_noise` (SineGen noise);
- stores the fixed conditioning tensors (prompt tokens/features and speaker
  embedding) as model buffers, leaving inputs `speech_tokens`, `flow_noise`,
  `phase` and `sine_noise`;
- implements STFT/ISTFT with real convolution, matmul and overlap-add ops
  (real/imaginary DFT matrices and a transposed convolution for overlap-add)
  instead of complex `torch.stft`/`torch.istft`;
- shims `Tensor.view_as` to `view` while tracing, because the relative-position
  attention `rel_shift` uses it and coremltools has no `view_as` converter.

The tiny upstream S3Gen-shaped vocoder used in tests (small channels, 16-point
STFT) reproduces the upstream flow + HiFiGAN waveform with injected noise to
less than 1e-4 max absolute difference, and its Core ML fp32/fp16 exports pass
the spectral check.

### Spectral check

`ptl model export --check` compares PyTorch and each exported model on
identical deterministic inputs. The printed `spectral_distance_db` is
`20 log10(|| |STFT(ref)| - |STFT(approx)| || / || |STFT(ref)| ||)`, and the pass
threshold is `<= -40 dB` (FR-2.6). The CLI prints one line per model and
`CHECK OK` or `CHECK FAIL`, exiting 1 on failure. Export tests skip when
`coremltools` is not installed.

Artifact sizes, hashes and the real-weight Core ML vs MPS `ptl bench`
comparison are recorded by the real-weight benchmark work in `results/bench/`.

### Serving with an exported vocoder

`ptl serve --vocoder torch|coreml|onnx` (and the local server started by
`ptl bench --engine coreml|onnx`) attaches an exported artifact with
`attach_exported_vocoder`; `--export-dir` defaults to `artifacts/export` and the
chosen artifact target lives under `<export-dir>/<target>/`. The wrapper
replaces `synth.s3gen` and is used by both streaming chunk vocoding and offline
`synthesize()`:

- For a request it picks the exported model for the speech-token length,
  preferring `fp16` over `fp32`, checks the conditioning digest recorded in the
  manifest (so an artifact exported for the default bundled voice does not
  silently serve a different voice), fills the declared noise inputs
  (`normal`/`uniform` tensors) and runs Core ML (compute units `ALL`) or
  onnxruntime (Core ML EP with CPU fallback).
- Missing artifact, missing runtime package, an unknown token length or a
  conditioning mismatch logs a warning and falls back to the original torch
  S3Gen; a missing artifact at startup also makes `/healthz` report
  `"vocoder": "torch"` (the vocoder actually in use). Per-request shape
  mismatches log a warning and fall back to torch for that chunk/request.
- The Python HTTP API, WebSocket handler and `/healthz` are unchanged: the
  effective vocoder name returned by `attach_exported_vocoder` is what the CLI
  passes to `run_server`/`create_app`; the local bench server does the same, so
  a bench run expecting `coreml` refuses a server that fell back to `torch`.

Tests use a deterministic tiny exported vocoder: streamed and offline output
stay within the -40 dB spectral tolerance of the torch path for both Core ML
and ONNX, missing artifacts and shape mismatches fall back with warnings, and
the CLI passes the effective vocoder to the server.

### ONNX export and the Core ML execution provider

`ptl model export --target onnx --out artifacts/export/` exports the same
vocoder adapter boundary to `artifacts/export/onnx/<precision>/tokens-<N>.onnx`
with the same `manifest.json` layout. Opset 17 is used: it is supported by
onnxruntime 1.32 and its Core ML execution provider, includes stable
LayerNormalization/Gelu/Resize operators, and avoids newer opset features that
the Core ML provider does not fully cover. The fp32 graph is exported with the
PyTorch ONNX exporter; the fp16 variant is converted from the fp32 graph with
`onnxruntime.transformers.float16.convert_float_to_float16(..., keep_io_types=True)`
so the model inputs/outputs stay fp32 while compute and weights run in fp16.

`ptl model export --target onnx --check` compares PyTorch with onnxruntime on
identical inputs. The runtime prefers `CoreMLExecutionProvider` with
`CPUExecutionProvider` as fallback; each `CheckResult` records the provider
that ran (`provider`) and the check prints the same spectral lines. On the tiny
vocoder the check passes through the Core ML provider in fp32 and fp16. On the
tiny S3Gen-shaped vocoder the fp32 Core ML execution provider fails to compile
its partition with

```
[ONNXRuntimeError] : 1 : FAIL : Error compiling model: compiler error: Espresso exception: "Invalid argument": generic_general_slice: Invalid values 8 in begin_ids for input_shape 1
```

so the check falls back to `CPUExecutionProvider` (the fp16 graph compiles and
runs on the Core ML provider); both fp32 (~-132 dB) and fp16 (~-64.5 dB) pass
the -40 dB threshold on CPU fallback. The ONNX runtime path therefore treats
Core ML EP as best-effort acceleration and CPU as the correctness fallback.
