# Integrations: research and interface notes

This document records the interface research behind the Pipecat and LiveKit
Agents integrations, the parts of the `/v1/stream` protocol each integration relies
on, and the pieces the protocol does not provide. It is the reference for
`integrations/pipecat/`, `integrations/livekit/`, and the shared conformance
suite in `integrations/conformance/`.

## Tested framework versions

| Framework | Distribution | Version read | Notes |
|---|---|---|---|
| Pipecat | `pipecat-ai` | 1.18.0 | Pulls `websockets>=13.1` and `pipecat-resampler` as base dependencies |
| LiveKit Agents | `livekit-agents` | 1.8.13 | Pulls `livekit==1.2.1` (the `rtc` audio types) |

The server contract is the frozen wire protocol in
`src/polyglot_tts/serve/protocol.py` (`SAMPLE_RATE = 24000`,
`ENCODING = "pcm_s16le"`, `CHANNELS = 1`, `MAX_TEXT_CHARS = 400`).

## The server contract as an integration sees it

`ptl serve` exposes a FastAPI application with these endpoints:

- `GET /healthz` returns `status`, `device`, `chip`, `languages`, `voices`,
  `engine`, `sample_rate`, `watermarked`.
- `GET /v1/languages` returns `{"languages": [...]}` (the eight target codes:
  `pa`, `ta`, `bn`, `ur`, `fa`, `uk`, `vi`, `ro`).
- `GET /v1/voices` returns `{"voices": [...]}` (preset voices only; `default`
  is always present).
- `POST /v1/tts` returns a WAV body (non-streaming convenience).
- `WS /v1/stream` is the streaming endpoint the integrations use.

### WebSocket messages

Client to server (JSON text frames, unknown fields are rejected):

```json
{"type": "synthesize", "request_id": "<id>", "text": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ", "language": "pa", "voice_id": "default", "system": "ft", "seed": 1337}
{"type": "cancel", "request_id": "<id>"}
```

`system` is `"base"` or `"ft"`; `voice_id` defaults to `"default"`; `seed`
defaults to `1337`; `text` is 1–400 characters; `language` is one of the eight
codes. `request_id` is client-chosen and echoed by the server.

Server to client:

- JSON `{"type": "start", "request_id": ..., "sample_rate": 24000, "encoding": "pcm_s16le", "channels": 1}`
  once validation and admission succeed.
- Zero or more binary frames: raw mono signed 16-bit little-endian PCM at the
  sample rate announced in `start`.
- JSON `{"type": "end", "request_id": ..., "audio_s": ..., "ttfa_ms": ..., "rtf": ..., "watermarked": ...}`
  when the stream finishes cleanly.
- JSON `{"type": "error", "request_id": ..., "code": "<code>", "message": ...}`
  with `code` in `unknown_voice`, `unsupported_language`, `text_too_long`,
  `nothing_to_say`, `busy`, `cancelled`, `internal`.

### Lifecycle details that shape the clients

- **One active request per connection.** While a request is streaming, a second
  `synthesize` on the same connection is answered with `error` code `busy` (for
  the new `request_id`) and the active request keeps streaming. A connection can
  be reused for further requests once the active one ends. Clients therefore
  either serialize requests per connection or open a connection per request.
- **Bounded server queue.** The server admits a bounded number of waiting
  requests; when the server queue is full, a new `synthesize` is answered with
  `error` code `busy` even on an otherwise idle connection. Clients should
  treat `busy` as transient and retry or avoid exceeding the queue capacity.
- **Errors can arrive before `start`.** Voice and language validation, text
  length validation, and queue admission all happen before `start`; clients
  must accept an `error` message as the response to any `synthesize`.
- **Cancellation.** Sending `{"type": "cancel", "request_id": <active id>}` stops
  the active request; the server answers with `error` code `cancelled` for that
  id and keeps the connection open and usable for the next `synthesize`. A
  `cancel` for an unknown or already finished id is ignored. Binary chunks may
  already be in flight when the client sends `cancel`, so clients drop chunks
  for a request they cancelled.
- **Fixed sample rate and format.** The server always streams 24 kHz mono
  PCM16LE; there is no negotiation field in `synthesize`, but the `start`
  message announces the rate and format so clients can adapt rather than assume.
- **No alignment data.** The protocol carries no word or character timestamps.
- **Invalid text edge case.** Text longer than 400 characters maps to
  `text_too_long`. Text with no letter or digit (empty, only punctuation, only
  an emoji) is rejected with `nothing_to_say`. Both integrations leave such text
  out instead of sending it.
- **Watermark.** Every real-engine output is watermarked before it reaches the
  server; `end.watermarked` reports it. Clients do not watermark again.

## Pipecat

### Packaging and community requirements

Pipecat's community-integration guide asks for a separate package and repository
with: source code, a single-file foundational example, a README (introduction,
install, pipeline usage, how to run the example, the tested Pipecat version),
a permissive licence (BSD-2-Clause like Pipecat, or equivalent), docstrings
following Pipecat's conventions, and a changelog. Listing requires a docs pull
request against `pipecat-ai/docs`: a row on
`api-reference/server/services/supported-services.mdx` with maintainer
`Community`, a dedicated service page under
`api-reference/server/services/<category>/` using the shared
`CommunityMaintained` snippet, navigation and redirect entries in `docs.json`,
and a 30–60 second demo video link in the PR description. The package is
`pipecat-polyglot-tts`, module `pipecat_polyglot_tts`, with BSD-2-Clause
licence text.

### Base classes

`pipecat.services.tts_service.WebsocketTTSService(TTSService, WebsocketService)`
is the base the service builds on. It combines:

- `TTSService` (`pipecat/services/tts_service.py`): text aggregation, audio
  contexts, frame emission, metrics, settings (`TTSSettings`), lifecycle.
- `WebsocketService` (`pipecat/services/websocket_service.py`): managed
  websocket connect helpers (`_websocket_connect`), the receive loop
  (`_receive_task_handler`), automatic reconnection with exponential backoff,
  keepalive hooks, and error reporting through a callback.

A concrete subclass implements:

- `run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]`
  (abstract on `TTSService`, decorated with `@traced_tts` from
  `pipecat.utils.tracing.service_decorators`). For websocket services it sends
  the request and yields `TTSStartedFrame` (when it opens the context) and
  `None`; audio arrives later in the receive loop.
- `_connect_websocket(self)` and `_disconnect_websocket(self)` (abstract on
  `WebsocketService`): open/close `self._websocket` via `self._websocket_connect`
  and call the `on_connected` / `on_disconnected` event handlers.
- `_receive_messages(self)` (abstract): iterate the websocket with
  `async for message in self._get_websocket()` and dispatch JSON text frames and
  binary audio.
- `_connect(self)` / `_disconnect(self)`: call the base implementation first,
  then connect/disconnect the socket and create/cancel the receive task
  (`self._receive_task = self.create_task(self._receive_task_handler(self._report_error))`).
- Optional: `can_generate_metrics()` returning `True`,
  `language_to_service_language(language)`, `_update_settings(delta)`,
  `on_audio_context_interrupted(context_id)`, `flush_audio(context_id)`, and
  `setup`/`start` overrides to connect.

`WebsocketTTSService` already implements `stop(EndFrame)`, `cancel(CancelFrame)`
and `cleanup()` to call `self._disconnect()`. `setup()` and `cleanup()` are the
only guaranteed lifecycle hooks; socket release belongs in `_disconnect()` so it
runs promptly on `stop`/`cancel` and again in `cleanup`.

### Frames and audio contexts

Input frames handled by `TTSService.process_frame`: `TextFrame` (aggregated by
the base), `AggregatedTextFrame`, `TTSSpeakFrame`, `InterruptionFrame`,
`TTSUpdateSettingsFrame`, `EndFrame`, `CancelFrame`. Output frames:

- `TTSStartedFrame(context_id=...)` opens a response.
- `TTSAudioRawFrame(audio: bytes, sample_rate: int, num_channels: int, context_id: str | None)`
  carries raw PCM16LE bytes. The base resamples any frame whose `sample_rate`
  differs from `self.sample_rate` (the pipeline output rate from `StartFrame`,
  unless a constructor `sample_rate` was passed) through `pipecat-resampler`, so
  the service can set each frame's `sample_rate` to the server-announced rate
  (24 kHz) and leave conversion to the base.
- `TTSTextFrame` is queued by the base itself in `_push_spoken_text` when
  `push_text_frames=True` (the default) and the request text is not skipped.
- `TTSStoppedFrame(context_id=...)` closes the response; the base finishes the
  TTS context on it.
- `ErrorFrame(error=...)` reports failures (pushed upstream through
  `push_error` / `_report_error`).

Audio contexts are keyed by `context_id`. A websocket service creates one with
`await self.create_audio_context(context_id)`, appends frames from the receive
loop with `await self.append_to_audio_context(context_id, frame)`, and ends it
with `await self.append_to_audio_context(context_id, TTSStoppedFrame(context_id=context_id))`
followed by `await self.remove_audio_context(context_id)`. Audio context queues
also preserve frame ordering for `TTSTextFrame` and held downstream frames, and
the playback task calls `on_audio_context_completed(context_id)` when a context
finishes playing. `tts_process_generator` expects websocket services to yield
`None` and to manage context lifetime from the receive loop.

`TTSService` ignores `run_tts` timing for `supports_processing_metrics` on
websocket services (`WebsocketTTSService.supports_processing_metrics` is
`False`); TTFB/TTFA and usage metrics are still available through
`start_ttfb_metrics()` / `stop_ttfb_metrics()` and
`start_tts_usage_metrics(text)`.

### Settings and language mapping

Services define a settings dataclass extending `TTSSettings`
(`pipecat/services/settings.py`, fields `model`, `voice`, `language`), expose it
as `Settings` on the class, build `default_settings`, apply an optional caller
`settings` with `apply_update`, and pass it to `super().__init__(settings=...)`.
Runtime updates arrive as `TTSUpdateSettingsFrame(delta=...)` and go through
`_update_settings(delta)`; the base converts `Language` enums to the stored
string via `language_to_service_language`. The Polyglot service adds
`system` (`"base"` / `"ft"`) and `seed` to its settings so callers can switch
systems or samples at runtime; all settings take effect on the next request.

Language mapping: accept the eight codes (`pa`, `ta`, `bn`, `ur`, `fa`, `uk`,
`vi`, `ro`) and the matching Pipecat `Language` members (`PA`, `PA_IN`, `TA`,
`TA_IN`, `BN`, `BN_IN`, `UR`, `UR_IN`, `FA`, `FA_IR`, `UK`, `UK_UA`, `VI`,
`VI_VN`, `RO`, `RO_RO`) mapped to those codes. `language_to_service_language`
returns `None` for other languages (Pipecat's unsupported-language signal);
unsupported languages pass through unchanged in the `synthesize` payload and
the server answers `unsupported_language`.

### Interruption handling

`TTSService._handle_interruption(InterruptionFrame, direction)` resets text
aggregation, drops interruptible audio contexts,
`on_audio_context_interrupted(context_id)` is called for each dropped context
while it is still registered, and the frame is forwarded downstream.
`WebsocketTTSService` does not reconnect on interruption (that is
`InterruptibleTTSService`, which reconnects because its providers cannot
cancel). Polyglot can stay on the same connection:

- Track `request_id -> context_id` for in-flight requests.
- Override `on_audio_context_interrupted(context_id)`: send
  `{"type": "cancel", "request_id": ...}` for that context's active request,
  mark it cancelled so late binary frames are discarded, and stop metrics.
- Treat the server's `error` with code `cancelled` for that id as the expected
  acknowledgement rather than a failure, and never append audio for a cancelled
  id to a context.
- `on_audio_context_completed(context_id)` cleans up request bookkeeping.

Because the server allows one active request per connection, the service must
serialize `synthesize` messages: a second sentence's `run_tts` waits for the
previous request on that connection to end (or be cancelled) before sending, or
uses a separate connection for concurrent contexts. The wait happens before the
new context is opened and before sending, so the previous response keeps its
`TTSTextFrame`/`TTSStoppedFrame` ordering.

### Long text (Pipecat)

Text longer than the server's 400-character limit is split in `run_tts` with
the same whitespace-aware `split_text` helper as the LiveKit plugin (cut at the
last space before 400 characters when possible, otherwise a hard cut). The
pieces are sent in order on the same request slot, each waiting for the
previous response's end before the next is sent, so audio stays contiguous.

### Error mapping (Pipecat)

| Server error / condition | Pipecat handling |
|---|---|
| `unknown_voice` | `ErrorFrame` naming the voice, `TTSStoppedFrame` to close the context; no reconnect (configuration error) |
| `unsupported_language` | `ErrorFrame` naming the language, `TTSStoppedFrame`; no reconnect |
| `text_too_long` | `ErrorFrame` explaining the 400-character limit, `TTSStoppedFrame`; no reconnect (local text over 400 characters is split before sending) |
| `nothing_to_say` | `ErrorFrame`, `TTSStoppedFrame`; no reconnect (not expected, such text is never sent) |
| `busy` | `ErrorFrame`; can also mean the bounded server queue is full, even when requests are serialized per connection |
| `cancelled` | Expected acknowledgement of a client cancel; no `ErrorFrame` |
| `internal` | `ErrorFrame` with the server message |
| websocket drop / connect failure | One immediate reconnect, then the next request connects (see below); `ErrorFrame` for audio that could not be spoken |

Errors found on the receive loop are reported upstream with
`push_error_frame(ErrorFrame(...))` (or the audio-context error path) and close
the affected context with `TTSStoppedFrame` so the pipeline does not stall
waiting for audio.

### Lost connections (Pipecat)

`WebsocketService` retries a lost connection three times with backoff and then
marks the service unusable for the rest of the session. A local server that
restarts and loads its models takes longer than that, so the service overrides
`_maybe_try_reconnect`:

- One reconnect is tried at once. If it fails, the next request connects. A new
  connection that drops before carrying any message is not chased either.
- A request cut off before its first audio frame is sent once more.
- A request cut off after that is reported with an `ErrorFrame` ("connection
  lost before the audio ended") and the rest of that reply is dropped. It is
  not sent again, which would repeat audio.
- A server that sends nothing for 30 s on a request is reported with an
  `ErrorFrame`, the reply ends and the connection is replaced. (LiveKit's own
  `APIConnectOptions.timeout`, 10 s by default, does the same there.)
- A reply spoken while the server is away reports an error and ends. Pipecat's
  own rule still applies: three replies in a row without any audio mark the
  service unusable (`max_consecutive_zero_audio_contexts`).

With `reconnect_on_error=False` the base behaviour is kept.

## LiveKit Agents

### Packaging

The plugin is `livekit-plugins-polyglot` (module `livekit.plugins.polyglot`),
licence Apache-2.0 like other LiveKit plugins. It ships the `livekit/plugins/polyglot/`
package inside a `livekit.plugins` namespace package; `livekit-agents` discovers
installed `livekit-plugins-*` packages through `pkgutil.iter_modules` on
`livekit.plugins.__path__`, and on import the package registers a
`livekit.agents.Plugin` instance (`PolyglotPlugin`) with
`Plugin.register_plugin`. Dependencies: `livekit-agents>=1.8,<1.9` and
`websockets`. `livekit.agents.tts` exports `TTS`, `TTSCapabilities`,
`ChunkedStream`, `SynthesizeStream`, `AudioEmitter`, `SynthesizedAudio`,
`SynthesizeStream` and `TTSError`. Language codes are normalized (`uk-UA` to
`uk`); unsupported languages pass through unchanged to the server, which
answers `unsupported_language` (mapped to a non-retryable `APIError`).

### Base class: `livekit.agents.tts.TTS`

`TTS` is generic and an `rtc.EventEmitter` (`metrics_collected`, `error`).
Subclass responsibilities:

- Call `super().__init__(capabilities=TTSCapabilities(streaming=True, aligned_transcript=False), sample_rate=24000, num_channels=1)`.
- Override `model` and `provider` properties (used in metrics and labels) and
  optionally `prewarm()` / `aclose()`.
- Implement `synthesize(self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS) -> ChunkedStream`.
- Implement `stream(self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS) -> SynthesizeStream`;
  the base raises `NotImplementedError` unless overridden, and
  `TTSCapabilities.streaming` must be `True` for the agent session to call it.
- `DEFAULT_API_CONNECT_OPTIONS` has `max_retry=3`, `retry_interval=2.0`,
  `timeout=10.0`.

The agent session (`livekit.agents.voice.agent`) drives speech through
`tts.stream(conn_options=...)`: it opens one stream per reply, pushes text
chunks with `stream.push_text(chunk)`, calls `stream.end_input()`, and yields
`ev.frame` from `async for ev in stream`. `synthesize()` is used by
`StreamAdapter` and non-streaming callers and returns a `ChunkedStream`.

### `ChunkedStream`

Subclass and implement `async def _run(self, output_emitter: AudioEmitter) -> None`:

1. `output_emitter.initialize(request_id=<id>, sample_rate=24000, num_channels=1, mime_type="audio/pcm", stream=False)`
   (non-streaming initializes one implicit segment).
2. Split text longer than 400 characters with `split_text` (the same
   whitespace-aware splitter as streaming) and send each piece as a sequential
   `synthesize` on a websocket connection, pushing each binary chunk with
   `output_emitter.push(chunk)`. `AudioEmitter` treats `mime_type="audio/pcm"`
   as raw PCM and frames it into 16-bit signed little-endian `rtc.AudioFrame`s
   (`frame_size_ms=200` by default) with progressive re-chunking.
3. Return; the base calls `output_emitter.end_input()` and `await output_emitter.join()`.
   A segment with no audio for non-empty input raises `APIError`.

The base `_main_task` retries `_run` while the raised `APIError` is `retryable`
and `conn_options.max_retry` is not exhausted, emits `TTSError` on the `error`
event, and closes gracefully without raising on `APIStatusError` 499. Frames
are exposed as `SynthesizedAudio(frame, request_id, is_final, segment_id,
delta_text)` from `__anext__`; `collect()` combines them into one frame. The
base monitors duration/TTFB and emits `TTSMetrics` (`streamed=False`).

### `SynthesizeStream`

Subclass and implement `async def _run(self, output_emitter: AudioEmitter) -> None`.
Input arrives on `self._input_ch` as `str` tokens, `self._FlushSentinel`
instances from `flush()`, and channel close from `end_input()`. In
`livekit-agents` 1.8.x a stream instance is single-segment: `push_text` logs a
deprecation warning and drops tokens pushed for a second segment, and the
framework opens a fresh stream per reply. The implementation therefore:

1. Feeds input tokens into a per-service
   `livekit.agents.tokenize.blingfire.SentenceTokenizer(retain_format=True)`
   stream (flush sentinels call `flush()` and channel close calls
   `end_input()`). Each finished sentence token is split at the server's
   400-character limit with `split_text` (whitespace-aware) and sent as
   sequential `synthesize` requests in order as soon as the sentence is
   detected, so the reply streams while the LLM is still generating text. One
   websocket connection is opened lazily per stream and reused across
   sentences; cancelling the stream sends `cancel` for any active request in a
   `finally` block and closes the connection.
2. Calls `self._mark_started()` when the first text is sent (metrics timing),
   and optionally `self._set_token_usage(...)`.
3. Initializes the emitter with `stream=True` and
   `start_segment(segment_id=<id>)`, pushes PCM bytes as binary chunks arrive,
   and returns when the segment's audio is complete. The base appends the final
   segment marker via `end_input()`. The base checks that
   `self._num_segments == output_emitter.num_segments` and that audio was
   pushed whenever text was pushed, so open and end exactly one segment.
4. The emitter emits `SynthesizedAudio` with `is_final=True` on the last audio
   of the segment, holds back a 10 ms tail to mark it, and produces 200 ms
   `rtc.AudioFrame`s (`data` is int16 interleaved signed little-endian, with
   `sample_rate`, `num_channels`, `samples_per_channel`).

`_main_task` retries a failed segment only if no audio has been pushed yet and
the error is retryable; it replays buffered input into a fresh channel. Errors
are surfaced through `_emit_error` (`TTSError` with `recoverable`) and re-raised
from iteration. `aclose()` cancels the main task and closes the event channels.

### Audio format and sample rate

`livekit.rtc.AudioFrame` is int16 signed little-endian interleaved PCM. The
plugin declares `sample_rate=24000` and `num_channels=1`, matching the server's
`pcm_s16le` 24 kHz mono stream, so binary chunks can be pushed to the emitter
without conversion. Consumers that need another rate (for example a 48 kHz room
track) resample the frames downstream with `rtc.AudioResampler` or the audio
output path; the plugin does not resample.

### A session over time (LiveKit)

- `update_options(language=..., voice_id=..., system=..., seed=...)` changes how
  later streams speak. A stream keeps the options it was created with.
- A stream holds one connection while the reply is written. If it has gone by
  the next sentence (the server restarted, or closed it as idle after 60 s), the
  plugin opens another and sends that sentence.
- Text with no letter or digit is not sent. A reply made only of such text plays
  10 ms of silence, because the base class fails a reply that produced no audio.
- `TTS.aclose()` closes the streams that are still open.

### Cancellation and errors (LiveKit)

- `aclose()` on either stream cancels the underlying task, which cancels `_run`.
  The plugin must close its websocket in a `finally` block (and may send
  `{"type": "cancel", "request_id": ...}` for the active request before closing);
  the server cancels its job when the connection drops.
- Error mapping: `unknown_voice`, `unsupported_language`, `text_too_long`,
  `nothing_to_say` are configuration/input errors → `APIError(message, body=..., retryable=False)`
  (no retry; reported through `TTSError(recoverable=False)` and raised);
  `busy`, `internal`, connection failures and timeouts → retryable
  `APIError` / `APIConnectionError`; `cancelled` is a clean stop of the request,
  not an error. `APIError`, `APIConnectionError`, `APITimeoutError` and
  `APIStatusError` are imported from the public `livekit.agents` exports.

## Protocol gaps and client-side handling

| Concern | What the protocol provides | How the integrations handle it | Server change needed |
|---|---|---|---|
| Sample-rate negotiation | No request field; `start` announces `sample_rate: 24000` | Pipecat's `TTSService` resamples each `TTSAudioRawFrame` from the announced rate to the pipeline rate; LiveKit declares 24 kHz and lets the agent audio path resample | None |
| PCM16 vs float32 | Fixed `pcm_s16le`, mono, announced in `start` | Both frameworks consume 16-bit signed LE PCM directly; no conversion in the plugin | None |
| Alignment / word timestamps | None; no timestamps in `end` or separate events | Pipecat works without word timestamps (no `add_word_timestamps`); LiveKit advertises `aligned_transcript=False`. Interruption is handled by cancel plus dropping in-flight audio | None for either integration; a future alignment message would require an alignment source in the model layer |
| Concurrent requests | One active request per connection; `busy` otherwise, and `busy` when the server queue is full | Serialize requests per connection or use one connection per active context/request; treat `busy` as transient | None |
| Cancellation acknowledgement | Server sends `error` code `cancelled` and keeps the connection open | Treated as expected completion of a cancel; late chunks for the cancelled id are dropped | None |
| Errors before `start` | Validation and admission errors arrive before any `start` frame | Clients accept `error` as a complete response to `synthesize` | None |
| Text length | 400-character maximum, `text_too_long` | Both integrations split longer input into sequential requests before sending (LiveKit chunked/stream, Pipecat `run_tts`); a returned `text_too_long` maps to a non-retryable framework error | None |

No server-side protocol change is required for either integration or the shared
conformance suite. If a future change adds alignment timestamps or a
sample-rate field, it should be added as new optional fields/messages so existing clients keep working.

## Shared conformance suite (integrations/conformance)

A small pytest suite, imported and run by both plugin test commands against a
fake-engine server on an ephemeral port, pins the contract above:

- message shapes: `synthesize` request fields, `start` / `end` / `error` payload
  fields, binary frames are even-length PCM16LE;
- chunk order: `start` precedes every binary chunk and `end`; chunks for one
  request are contiguous; total decoded duration matches `end.audio_s`;
- sample rate and channels: `start.sample_rate == 24000`, `encoding ==
  "pcm_s16le"`, `channels == 1`, and emitted frame durations match byte counts;
- cancel semantics: `cancel` yields `error` code `cancelled`, stops further
  audio within at most one chunk, and the connection accepts the next request;
- error codes: `unknown_voice`, `unsupported_language`, `text_too_long`,
  `nothing_to_say`, `busy` (second concurrent request on one connection or full server queue),
  `cancelled`, and malformed JSON;
- connection reuse: sequential requests on one connection work.
