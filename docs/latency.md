# Latency engineering: design and constraints

How fast the server speaks, where the time goes, and what was done about it.
Measured numbers name the machine and its load; the raw results are in
`results/bench/`.

## Speech on an Apple GPU

Measured on an Apple M5 with 32 GB, on one fine-tuned Punjabi sentence of 5.6
seconds (139 speech tokens), streamed, warm, with real weights. Both versions ran
back to back on 24 December 2026.

| | Before | After | Target |
|---|---:|---:|---:|
| First sound | 7.6 s | 1.56 s | 0.8 s |
| Whole sentence | 41.9 s | 7.9 s | 5.6 s |
| Seconds of sound per second | 0.13 | 0.71 | 1.0 |
| Memory after five sentences | 18 GB | 8.5 GB | |

Other programs were using the Mac: the load average was 21 falling to 16
before, and 13 falling to 11 after, so part of the gap is load. The earlier code
measured on a quieter machine gave 3.4 s to first sound and 0.30 seconds of sound
per second (`results/bench/apple-m5.json`). That file hasn't been measured again
with the new code.

### Where the time goes

The same sentence with a timer around each stage, waiting for the GPU before and
after. Total seconds:

| Stage | Calls | Before | After |
|---|---:|---:|---:|
| Text and voice | 1 | 0.01 | 0.00 |
| Prompt (prefill) | 1 | 0.40 | 0.12 |
| Transformer steps | 139 | 16.3 | 4.26 |
| Alignment check | 140 | 0.10 | in sampling |
| Sampling | 140 | 0.96 | 0.14 |
| Vocoder: tokens to mel spectrogram | 4 | 9.31 | 2.93 |
| Vocoder: mel spectrogram to sound | 4 | 0.81 | 0.39 |
| Watermark | 4 | 0.05 | 0.03 |

Copies between GPU and CPU aren't a row of their own. Before, their cost was part
of the alignment check and of sampling, which read values back several times per
token. Now one step hands over the logits and three rows of attention together.
In the first sound, the 25 tokens of the first chunk take about 0.8 s and its
vocoder pass about 0.7 s.

`python -m polyglot_tts.model.profile --text "…" --lang pa` prints this profile.

### What was slow, and what changed

PyTorch sends an Apple GPU one small operation at a time from Python. About two
thirds of a transformer step was that sending, not the arithmetic.

- **The transformer runs in MLX** (`model/mlx_backbone.py`), which submits a whole
  step at once. Its matrix products are kept at full 32-bit precision
  (`MLX_ENABLE_TF32=0`, set for the whole process); the M5's faster default moves
  logits by about 1e-3.
- **Sampling runs on the CPU** (`model/decode.py`), with random numbers fetched
  from the GPU's generator 32 steps at a time, so a seed draws what it drew before.
- **The vocoder's ten diffusion steps run in MLX** (`model/mlx_vocoder.py`),
  submitted together.
- **Memory stays level.** Before, the process grew from 5.6 GB to 14 GB in its
  first sentence and to 18 GB by the fifth, which pushed a 32 GB Mac into swap.
  Now it starts at 7.9 GB, because MLX holds its own copy of the transformer
  (2.2 GB), and was at 8.5 GB after the same five. MLX may keep 512 MB of freed
  buffers; without that limit it grew by about 1 GB per sentence.

`decoder` in the model config chooses: `auto` (MLX on an Apple GPU if it's
installed with the `mlx` extra, otherwise PyTorch), `mlx` or `torch`. `/healthz`
reports the one in use. Batches (`--batching`) use the same one.

### Is it the same speech?

- **Tokens:** 20 sentences in 8 languages, base and fine-tuned, fixed seeds: 39 of
  40 clips have the same tokens as before. The other (Tamil, base) differs from
  token 220 on. There the two best candidates were 7 millionths apart, about the
  size of the rounding difference between MLX and PyTorch. With `decoder: torch`
  that clip has its old tokens too.
- **Sound:** for the same tokens, the MLX vocoder's output in 32 bits differs from
  PyTorch's by 71 to 98 dB below the speech in 8 clips. That can't be heard, but
  files aren't bit-identical. The next section is about 16 bits.

### Half precision in the vocoder

The vocoder's diffusion network now computes in 16 bits; the steps between its
passes stay in 32. The table above was measured before that. On the first chunk of
six sentences the vocoder's pass went from 0.68 to 0.42 s. In whole streams of two
sentences, with the settings in random order and the better of two runs each, first
sound went from 1.60 to 1.29 s (load average 11 to 19).

For the same tokens and noise, the sound differs from 32 bits by 22 to 33 dB below
the speech in ten clips, or 0.06 to 0.13 dB in a log-mel spectrum. Another seed
changes that spectrum by 3.3 dB. If a value overflows 16 bits, that part is done
again in PyTorch.

A speech recogniser hears the same words. 20 fine-tuned clips each in Ukrainian and
Tamil were made twice from the same tokens and noise. All 20 Ukrainian transcripts
are identical (character error rate 10.82%). So are 18 of the 20 Tamil ones; the
other two are slightly worse in 16 bits, which moves the rate from 14.59 to 14.74%.
That rules out a clear loss, not a small one. Nobody has compared the two by ear yet.

### What is left

The target of 0.8 s counts the first sound of speech that then plays without a
pause. The M5 is far from that: it makes about 0.7 seconds of sound per second, so
for a sentence of 7 seconds a listener has to buffer about 4.7 s first. That goes
away only when speech is made faster than it plays.

First sound alone comes after 1.29 s, and a smaller first chunk is a trade-off: it
starts sooner and then pauses. On real weights:

| First chunk | First sound | Longest pause after it | First chunk against the whole clip |
|---|---:|---:|---:|
| 25 tokens (default) | 1.29 s | 1.9 s | 4.95 dB |
| 12 tokens | 1.03 s | 2.7 s | 5.60 dB |
| 10 tokens | 1.05 s | 2.4 s | 5.85 dB |
| 10 tokens, then chunks of 25 | 0.88 s | 1.4 s | 5.85 dB |
| 6 tokens | not timed | | 6.36 dB |

The last column is the log-mel distance to the clip made in one piece; two such
clips with different seeds are 4.2 to 4.9 dB apart. The join after the first chunk
is about equally good from 8 to 25 tokens. The times of the last runs scatter by
about 0.1 to 0.4 s.

The default stays at 25 tokens. Playback runs dry after the first chunk whatever
its size, and a shorter one moves the wait from before the first word to just after
it. `first_chunk_tokens` sets it.

Also tried, and not used:

- **Fewer diffusion steps.** Six instead of ten save about 0.1 s. By this measure
  that costs nothing at 25 tokens (5.2 against 5.4 dB) and a little at 10 (7.9
  against 7.3); four steps are clearly worse (7.0 at 25 tokens). Six are worth a
  listening test. (These come from another run than the table, so compare them
  only with each other.)
- **A 3-second voice sample** in place of 6: 0.2 s faster in 32 bits, 5.9 against
  5.4 dB.
- **Noise tied to the position in the clip**, so that neighbouring chunks would
  match at the join: no difference. The two sides of a join still differ like
  unrelated signals, most likely because the wave generator starts at a new phase
  in each pass.

Most of the remaining time is the transformer, about 30 ms per token. Running it in
16 bits would change which tokens are drawn, so it needs an evaluation, not only a
timing.

## Batched decoding in MLX

Where the transformer runs in MLX, `model/mlx_batch.py` advances up to four
requests by one token per step. They can be in different languages and systems.

Each request keeps what is its own: key/value cache, position, adapter, random
draws and alignment check. Only the products with the large shared matrices take
all requests at once (`step_together` in `model/mlx_backbone.py`). So nothing is
padded or masked, a request can join or leave between any two steps, and each gets
the tokens it would get alone. On the tiny model the tests check that for tokens
and sound, across languages and systems, and with requests that join late, are
cancelled or can't start.

A single request takes the same path with one member. The vocoder still runs once
per request and chunk. How fast a shared step is on real weights hasn't been
measured.

## Batched decoding in PyTorch

This is the path for machines without MLX and for `decoder: torch`.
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
  `max_new_tokens` is marked finished, its rows are dropped from the KV cache
  and its slot is free for later continuous admission. `cancel(index)` does
  the same for a cancelled request.
- **Batch of one**: uses the same batched graph without padding; tiny-model
  tests verify bit-identical tokens, chunks and wav for the single-request
  stream. For batches of two or more, padding changes floating-point reduction
  order slightly (around 1e-7 in the tiny-model checks); the discrete token
  streams are identical under the tested seeds and sampling parameters.

### Backbone state and cleanup

The shared backbone's forward hooks (including the transformers
output-capturing hooks), the output-capturing marker and the attention config
are snapshotted with `model.attention.restore_attention_state` on the first
step and restored by `close()`, `decode_all()` completion, cancellation of the
last request, or an exception during a forward.

### Constraints and next steps

- Continuous admission lets the micro-batching worker in `serve/` add
  compatible queued requests to a running batch through `admit(req)`; finished
  or cancelled rows are dropped and freed slots are reused. Old batches stop
  admitting after `MAX_NEW_TOKENS` decode steps so same-language streams cannot
  starve other languages.
- Cache columns no active row uses are trimmed after drop/merge/admission, so
  the cache stays bounded by the active prefills plus `MAX_NEW_TOKENS`; a
  batch with no active rows closes and leaves no extra cache rows behind.
- Unit tests run on the tiny CPU model. With real weights only the server without
  batching has been measured (`results/bench/apple-m5.json`). What to expect from
  batching is under "What batching and Core ML can gain".

## Micro-batching worker

`Engine(synthesizer, batching=N)` with `ptl serve --batching N` (1 to 4)
groups queued streaming requests. The worker thread uses a thread-safe bounded
FIFO job queue with the same queue depth and `busy` semantics as before. The
oldest queued request anchors a batch; the worker scans the queue in FIFO
order and takes up to `N - 1` later requests with the same
`(language, system)` and chunk schedule, leaving incompatible requests in
place. The next batch always starts from the oldest remaining request, so
other languages cannot be starved. When batches run in MLX, language and system
don't matter, and only the chunk schedule has to match. Requests are never delayed to fill a batch:
batching only combines requests already queued when the anchor is picked.

- The batch runs through `ChatterboxSynth.start_batch(...)`, which wraps
  `MlxBatchDecoder` or `BatchedDecoder` and one `StreamEmitter` per request. `StreamEmitter` is the
  chunk emission logic shared with `ChatterboxStream`: first chunk after 25
  tokens, then every 50, 25 tokens of left context, 20 ms crossfade and
  per-chunk watermark. Each request's chunk sizes and concatenated audio match
  the single-request stream.
- The worker advances the session one decoding step at a time, posts each
  request's chunks independently to its own job queue, and reports the usual
  per-job TTFA/RTF/audio statistics on completion.
- Cancelling a job or losing its client calls `session.cancel(index)`; its
  rows leave the batch and the remaining requests continue with
  unchanged output.
- An error stays with its own request. If a batch can't start because the model
  refuses one of its requests, the first one that can start begins and the others
  join it. If making one request's sound fails, the others go on. An error in the
  shared transformer step still ends all of them.
- `serve/batch_fake.py` provides `BatchingFakeSynthesizer` (the frozen
  `fakes.py` is untouched) with the same deterministic tones and chunk sizes as
  `FakeSynthesizer`, used by serving tests to exercise batching,
  cancel-one-of-batch, fairness and bounded-queue semantics.
- `--batching` values outside 1 to 4 are rejected; `/healthz` reports the
  configured batching. Mixed-language and mixed-system batches are refused by
  both the scheduler and `BatchedDecoder` in PyTorch; there a batch is same-language (and
  same-system) only, so mixed-language load gains little from micro-batching
  because each language still needs its own forward pass.
- Continuous admission: a running batch tops up free slots each step with
  queued requests that share its language, system and chunk schedule.
  `BatchedDecoder.admit(req)` prefills the new request alone, samples its
  first token, pads and merges its KV cache rows into the active cache (keeping
  per-request attention masks and RoPE positions), and reuses freed rows from
  finished or cancelled requests; finished rows are dropped instead of running
  dummy forwards. Cache columns no active row's mask uses are trimmed after
  steps/admissions, so a long-lived churning batch keeps its cache bounded by
  the active prefills plus `MAX_NEW_TOKENS`. The worker only tops up from the
  compatible FIFO prefix of the queue (stopping at the first older waiting job
  of another language/system/schedule) and stops admitting once the batch is
  `MAX_NEW_TOKENS` decode steps old, so a same-language stream cannot starve
  other languages.

## What batching and Core ML can gain

Worked out on 24 December 2026 from the profile at the top of this page and from
the PyTorch timings of the same day. **Batching and the exported vocoder haven't
been measured on real weights.** The targets are 1.5 times the throughput with 16
listeners, and a first sound with 4 listeners that is no later than without
batching.

One second of sound takes 25 tokens. The time for it:

| Stage | Seconds |
|---|---:|
| Transformer steps in MLX, 30.3 ms each | 0.77 |
| Vocoder, in 16 bits | 0.37 |
| Prompt, sampling and watermark | 0.05 |
| Together | 1.19 |

The vocoder's figure is its time in 32 bits (0.60), scaled by the gain on the first
chunk (0.68 to 0.42 s).

- **A batch in PyTorch won't reach the target.** A step for one request took 116 ms
  there, 84 of them for sending the work to the GPU. A batch sends as much once
  for everyone. If the arithmetic for four took no longer than for one, that would
  be 29 ms per token, about what MLX needs for one request alone. If it took four
  times as long, it would be 53 ms. With the vocoder that makes 0.7 to 1.1 times
  the throughput. The Mac was busier during the PyTorch run (load average 16 to 21,
  against 11 to 13), so this favours MLX somewhat.
- **A batch in MLX could.** Only the transformer is shared; the vocoder still runs
  once per request. So the limit with four requests is 1.9 times, and 1.5 times
  needs a step for four in at most 59 ms, about twice the step for one. How long
  such a step takes isn't known.
- **The languages have to share a batch.** `ptl bench` reads sentences in eight
  languages. With `--requests 64 --batching 4` and one language per batch, the
  scheduler had 1.0 requests per step with 4 listeners and 1.8 with 16. At 1.8 the
  limit is 1.4 times, even if a step for two took no longer than for one. With mixed
  languages, as in MLX, it has 3.4 and 3.9. (Counted with the real client, server and
  scheduler and generated tones for speech.)
- **The comparison needs a new baseline.** `results/bench/apple-m5.json` was
  measured with the PyTorch decoder and repetition rule 2: 0.32 seconds of sound per
  second with 16 listeners. The MLX decoder made 0.71 for a single sentence, so it would
  probably pass 1.5 times without any batching.
- **Core ML replaces only the vocoder.** If it took no time at all, throughput would
  rise 1.5 times, and the first sound would come about 0.4 s earlier. The exported
  models cover chunks of 25 and 75 tokens; the end of a sentence uses the normal
  vocoder.

## Vocoder export

### Export boundary and artifacts

`ptl model export --target coreml --out artifacts/export/` exports the S3Gen
vocoder as one Core ML model per precision and token length under
`artifacts/export/coreml/<precision>/tokens-<N>.mlpackage`, with
`artifacts/export/coreml/manifest.json` listing each model's input names,
dtypes, kinds and shapes plus its output shape. Default token lengths are 25
(the first streaming chunk) and 75 (later chunks with 25 tokens of left
context); both `fp32` and `fp16` are exported. Requests whose token length has
no exported model (including offline `synthesize()` with a full utterance and
short final streaming tails) use the normal vocoder in serving and log
that expected fallback at debug level.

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
threshold is `<= -40 dB`. The CLI prints one line per model and
`CHECK OK` or `CHECK FAIL`, exiting 1 on failure. Export tests skip when
`coremltools` is not installed.

The exported vocoder hasn't been compared with the normal one on real weights yet.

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
- `torch` in `/healthz` and in benchmark files means the normal vocoder. On an Apple
  GPU its diffusion steps run in MLX, so that is what an exported vocoder is
  compared with.

Tests use a deterministic tiny exported vocoder: streamed and offline output
stay within the -40 dB spectral tolerance of the torch path for both Core ML
and ONNX, missing artifacts and shape mismatches fall back with warnings (unsupported token lengths at debug), and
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

## T3 decoder export feasibility

Time-boxed investigation on the tiny randomly initialised T3 model (2-layer
Llama backbone, hidden size 64, 8194 speech tokens) using `coremltools` 9.0
with the TorchScript frontend (`ct.convert(..., convert_to="mlprogram",
compute_precision=FLOAT32, minimum_deployment_target=macOS15,
compute_units=CPU_ONLY)`). No real-weight conversion or benchmark was run for
this investigation.

### What converts

- **Prefill forward**: `T3HuggingfaceBackend` with `inputs_embeds` shape
  (2, 16, 64), `use_cache=True`, `output_hidden_states=True` and logits output
  (2, 16, 8194) converts cleanly (271 MIL ops).
- **Prefill with flattened KV cache outputs**: returning the logits plus each
  layer's key/value tensors as separate outputs converts cleanly (284 MIL ops;
  `Tuple detected at graph output. This will be flattened in the converted
  model.`). Input and output tensors must have distinct names: reusing the
  same names fails with
  `ValueError: Var names ['past_2', 'past_3', 'past_1'] is used both as function's input and output`
  (renaming to `in_kv_*`/`out_kv_*` fixes it).
- **Single decoder step with an explicit KV cache**: constructing a
  `transformers.cache_utils.DynamicCache(ddp_cache_data=[(k0, v0), ...])` from
  graph inputs and calling the backend with `inputs_embeds` shape (2, 1, 64)
  converts cleanly (321 MIL ops), producing logits and updated cache tensors
  as five outputs. Transformers 5.2 no longer accepts a plain tuple cache
  (`AttributeError: 'tuple' object has no attribute 'get_seq_length'`), so the
  wrapper must build a `DynamicCache`.
- **Simple sampling pieces**: `RepetitionPenaltyLogitsProcessor`, temperature
  scaling, `torch.softmax`, `torch.multinomial(probs, num_samples=1)` and
  `torch.argmax` each convert on their own.

### What does not convert cleanly

- **Min-p sampling (`MinPLogitsWarper(min_p=0.05)`)**: PyTorch tracing fails
  inside the in-place scatter used to mask removed tokens:
  `RuntimeError: 0 INTERNAL ASSERT FAILED at ".../torch/csrc/jit/ir/alias_analysis.cpp":623 ... We don't have an op for aten::scatter_ but it isn't a special case. Argument types: Tensor, int, Tensor, bool`.
- **Top-p sampling (`TopPLogitsWarper(top_p=0.95)`)**: conversion fails in the
  MIL frontend:
  `ValueError: Op "indices_to_remove" (op_type: scatter_along_axis) Input data="sorted_indices_to_remove_internal_tensor_assign_1" expects tensor or scalar of dtype from type domain ['fp16', 'fp32', 'int32'] but got tensor[1,8194,bool]`.
- **Alignment analyzer**: the streaming path builds an upstream
  `AlignmentStreamAnalyzer` that hooks three backbone attention layers and
  inspects attention weights during every token step. Those hooks/appearance
  are host-side state outside the exported graph; replicating it would need a
  rewritten export-friendly analyzer consuming returned attention tensors (or
  disabling integrity checks, changing output tokens).
- **Autoregressive loop and cache plumbing**: Core ML has no built-in
  multi-step generation loop here; the Python host must still loop one token at
  a time, pass the flattened KV cache in and out on every step, run CFG and
  min-p/top-p/stop handling (or replace with a custom converted sampler), and
  handle EOS/word alignment. That means large cache tensors cross the
  Python/Core ML boundary per token (30 layers × key/value for the 0.5B T3).
- **Batched decoding**: padding masks and per-row KV caches would require
  another set of explicit mask/cache inputs; not investigated beyond the
  single-request step.

### Expected gain and recommendation

The T3 0.5B Llama backbone is the dominant per-token cost left after the
vocoder export, so moving its per-token forward pass to the Neural Engine/GPU
could in principle reduce TTFA and RTF. However, the current cleanly convertible
pieces only cover the matrix work: the decode loop still runs in Python, the
KV cache must be marshalled as graph inputs/outputs on every token (Core ML
stateful models were not used here), and the default sampling parameters
(min-p 0.05, top-p 0.95) do not convert without replacing the upstream warpers.
Without stateful cache support and a custom exportable sampler, per-token call
and transfer overhead is likely to consume much of the gain, especially at the
short chunk sizes used in streaming.

**Outcome:** the decoder isn't exported to Core ML. On Apple GPUs it runs in MLX
instead (see "Speech on an Apple GPU" above), which keeps the loop in Python but
sends each step to the GPU as one piece, and needs no exportable sampler.

## Streaming first-chunk latency audit

Profile target: tiny randomly initialised T3 (2 layers, hidden size 64, CPU),
`FakeS3Gen` test vocoder, real Perth watermarker, `system="ft"`, Punjabi text
`ਸਤ ਸ੍ਰੀ ਅਕਾਲ ਜੀ`, `first_chunk_tokens=25`, `chunk_tokens=50`, decode cap 40
tokens. Measurements are warm requests (after two warm-ups), median of 15
requests per process, two consecutive runs averaged; times are milliseconds.
"WebSocket send" is the server-side duration of the first binary frame's
`send_bytes` call on a live `Engine` + `create_app` server (client-observed
TTFA is about 3–4 ms higher with event-loop/transport scheduling noise of
~1–3 ms). Prefill is the first backbone forward; "first 25 tokens" is the
decode/sampling/analyzer loop after the prefill forward up to the 25th token;
vocoder and watermark are the first chunk's passes.

| Stage | Before (ms) | After (ms) | Note |
|---|---:|---:|---|
| Text tokenisation | 0.038 | 0.005 | Cached text-token tensor by `(system, language, text)` (LRU 256); returns a clone |
| Conditioning / request prep | 1.180 | 0.163 | Voice registry read once per synth; adapter rows and LoRA controller reused; active same-language fast path; T3 conditioning embedding computed once per voice |
| T3 prefill | 0.526 | 0.546 | Unchanged (noise) |
| First 25 tokens (decode/sampling/analyzer) | 20.660 | 20.843 | Tiny CPU unchanged; removed per-token `cfg` tensor creation, second host copy on yield, and analyzer `.item()` sync |
| Vocoder (fake tiny vocoder) | 0.084 | 0.092 | Unchanged (noise); real S3Gen/export timings belong to bench results |
| Watermark (Perth) | 2.745 | 2.920 | Unchanged (noise) |
| First-chunk synth total (build + decode + vocode + watermark) | 25.150 | 24.794 | Stream build alone: 1.27 → 0.17 ms |
| WebSocket send (first frame) | 1.207 | 1.291 | Unchanged within noise |

Before the audit, every streaming request rebuilt a fresh `T3Cond` clone,
ran `prepare_conditioning` through the conditioner, re-tokenised the text,
re-read the voice registry YAML twice (`_validate` and `_conditionals`), and
on each `ft` request re-activated the adapter and re-loaded
`text_rows.safetensors` from disk. Those caches only remove duplicate work:
cold first requests still compute each value once, and all decoding maths,
sampling order, crossfade and watermarking are unchanged. Bit-identical output
golden tests (exact token sequences, chunk lengths and float32 audio SHA-256
for base, ft and multilingual tiny streams) live in
`tests/model/test_ttfa_audit.py`, alongside tests that tokenisation,
conditioning, adapter-row loading and registry loading each happen once.

### Quantified expected gain from the first-chunk profile

The streaming first-chunk profile above (warm tiny-model CPU request, 25-token
first chunk, real Perth watermarker, including the server-side first-frame
send) gives an upper bound on what moving T3 decoding to an exported model can
save before any export overhead:

| Stage | ms | Share of first-chunk latency (~26.1 ms) |
|---|---:|---:|
| T3 prefill (one-time per request) | 0.546 | 2.1% |
| First 25 tokens (decode/sampling/analyzer) | 20.843 | 79.9% |
| Conditioning/request prep | 0.163 | 0.6% |
| Vocoder (test tiny vocoder) | 0.092 | 0.4% |
| Watermark (Perth) | 2.920 | 11.2% |
| WebSocket send (first frame) | 1.291 | 4.9% |

T3 decoding (prefill + first 25 tokens) is 21.39 ms of the ~26.1 ms total
(82.0%), with the four token-loop stages before the first chunk averaging
about 0.834 ms per token on this tiny 2-layer model. If an exported T3 decoder
ran with zero host overhead, the maximum possible first-chunk TTFA saving
would therefore be about 82% (21.4 ms on this profile); exporting only the
prefill forward could save at most 2.1% and is not worthwhile. For a relative
exported-step cost `r = t_exported_step / t_torch_step`, the ideal TTFA
reduction is `82% x (1 - r)`: `r = 0.5` gives ~41%, `r = 0.75` gives ~20%, and
`r = 0.9` gives only ~8%, before counting KV-cache marshalling and the Python
loop, sampling and alignment analysis, which stay on the host.

On the real model the share is smaller, because its vocoder is a real one: the
prompt and the first 25 tokens took about half of the first sound in PyTorch, and
0.85 of 1.56 s in MLX. So 82% is the limit for the tiny model only.

## Repetition-stop truncation audit

An earlier evaluation on FLEURS, made with rule 2 (100 utterances per
language), showed that the upstream alignment analyzer's repetition rule stops
many sentences before the text is finished. The table counts outputs whose
normalised transcript is under 60 % or 80 % of the normalised reference
length, the `short_output` flag, runaways (audio longer than twice `gt`), and
the `forcing EOS ... token_repetition=True` log lines per language:

| Language | base <60 % | ft <60 % | base <80 % | ft <80 % | base short / runaway | ft short / runaway | forced token_repetition lines |
|---|---:|---:|---:|---:|---:|---:|---:|
| uk | 17 | 15 | 25 | 22 | 3 / 0 | 0 / 0 | 189 |
| ro | 37 | 23 | 44 | 26 | 3 / 0 | 6 / 0 | 183 |
| pa | 40 | 10 | 62 | 24 | 7 / 12 | 3 / 0 | 196 |
| ta | 73 | 18 | 79 | 19 | 1 / 7 | 0 / 0 | 189 |
| bn | 47 | 11 | 63 | 22 | 10 / 9 | 0 / 0 | 181 |

Forced token-repetition stops occur 181–196 times per language across base
and ft (~0.9–1.0 per utterance). Upstream does not gate `token_repetition` on
the alignment reaching the end of the text; old eval logs did not record
`text_position`, so the runner now logs the analyzer's `text_position`,
text length, alignment percentage, speech-token count and configured
`repetition_stop` value at every token-repetition forced stop. Parsing the
`Sampling` progress at the forced stops in the stored logs gives medians of
148–170 speech tokens (IQR 76–232, min 15–18, max 316–928); 155–169 of each
language's forced stops happened before 250 speech tokens, while the
sentences average roughly 250 tokens.

### Configurable repetition rule

`ChatterboxSynth` and `ModelConfig` accept `repetition_stop`. The default is `3`,
set once in `polyglot_tts/config.py` and used when `configs/model.yaml` doesn't
name a rule:

- `3` (or `"default"`): stop on three consecutive identical speech tokens after
  the 15-token warm-up guard.
- `2` (or `"upstream"`): upstream behaviour, stop on two.
- an integer `N >= 2` (or `"N"`/`"Nx"`): stop only after `N` consecutive
  identical speech tokens.
- `"aligned80"` (general `"alignedP"`, 1–100 %): honour the upstream
  two-repeat rule only once the analyzer's alignment position reaches `P` %
  of the text tokens.
- `"N@alignedP"`: combine both gates.

The same rule is wired through offline synthesis, streaming, batching and the
sample clips written during training, for base and ft. The server, `ptl say`,
`ptl eval`, the site's clips and the demo read the default from the settings.
`--repetition-stop 2` on `ptl serve` and `ptl eval`, or `repetition_stop: 2` in
`configs/model.yaml`, brings the old rule back.

`ptl eval` keeps the audio of every rule but `2` in a folder of its own and
records the rule in `results/eval/<lang>.json` (and code-switch results);
`/healthz` and `results/bench/<chip>.json` record it for serving and benchmarks.
A result file that names no rule was made with `2`.

### Why three

With two, many sentences were cut off. 100 fine-tuned sentences each, same seeds.
"Cut off" means under 60% of the real recording's length with a character error
rate above 0.25; the ranges are 95% intervals.

| | Rule 2 | Rule 3 |
|---|---:|---:|
| Ukrainian, error rate | 0.181 | 0.071 (0.044 to 0.108) |
| Ukrainian, cut off | 24 | 4 |
| Tamil, error rate | 0.178 (0.143 to 0.220) | 0.134 (0.112 to 0.160) |
| Tamil, cut off | 13 | 4 |

No fine-tuned clip ran on to more than twice the real length. In Tamil the base
model does so more often than before, 17 clips against 7. Rule 3 missed limits
that were set before the comparison. In Tamil, 15 of 100 clips are still under 60%
of the real length, and the limit was 12; every rule missed that one. The base
model's Tamil error rate went from 0.952 to 0.959, and the limit was no increase.
That change is within chance (95% interval of the difference -0.047 to +0.061), so
rule 3 was chosen although it misses the limit as written. Rules that wait for 80%
of the text made the base model clearly worse in Tamil and were ruled out.
