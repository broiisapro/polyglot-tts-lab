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
- `docs/latency.md` will gain the Core ML / ONNX vocoder export notes and the
  streaming first-chunk profile table as those tasks land.
