# Shared protocol conformance suite

`conformance_suite.py` pins the Polyglot TTS Lab `/v1/stream` WebSocket
protocol with raw protocol checks (no plugin code), run against the
repository's fake-engine server on an ephemeral port:

- **Message shapes:** exact fields of `start`, `end` and `error` messages;
  binary chunks are non-empty, even-length PCM16LE.
- **Chunk order and sample rate:** `start` first, contiguous binary chunks,
  `end` last; `sample_rate == 24000`, `encoding == "pcm_s16le"`,
  `channels == 1`; decoded duration matches `end.audio_s` and the fake
  engine's expected duration.
- **Connection reuse:** sequential requests on one connection echo their own
  `request_id`s with no stray frames.
- **Cancel semantics:** `cancel` stops audio within at most one more chunk,
  answers with `error` code `cancelled` for the active id, and leaves the
  connection usable for the next request.
- **Error codes and shapes:** `unknown_voice`, `unsupported_language`,
  `text_too_long`, `nothing_to_say`, malformed JSON, unknown message type and an extra field
  return the exact error shape; the connection stays usable after an error.
- **Busy:** a second `synthesize` while a request is active answers `error`
  code `busy` for the new id while the active request completes.

## Rough conversations

`rough_server.py` is shared by each plugin's `tests/test_rough_conversation.py`:
the same server on a fixed address that can be stopped and started again, a
proxy that drops connections without a closing handshake, and checks for audio,
sockets and tasks. Those tests cover interruptions, quick turns, replies with
nothing to say, a change of language, a server that goes away or is slow, and
closing while audio is arriving.

## Running

Both plugins run this suite as part of their own test command via
`tests/test_conformance.py`:

```bash
uv run --project integrations/pipecat pytest integrations/pipecat
uv run --project integrations/livekit pytest integrations/livekit -q
```

Standalone from the repository root environment:

```bash
uv run pytest integrations/conformance -q
```

The suite loads no model weights and starts the fake server in-process.
