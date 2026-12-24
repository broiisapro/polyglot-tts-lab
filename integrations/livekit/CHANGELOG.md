# Changelog

## 0.1.0

- Initial release: `livekit.plugins.polyglot.TTS` (a `livekit.agents.tts.TTS`
  subclass with `streaming=True`) for LiveKit Agents 1.8.x, using the Polyglot
  TTS Lab `/v1/stream` WebSocket endpoint.
- `synthesize()` via `ChunkedStream` and `stream()` via `SynthesizeStream`,
  24 kHz mono `rtc.AudioFrame`s through `AudioEmitter`, 400-character request
  splitting, cancellation with a `cancel` message, and `APIError` mapping with
  retryable flags.
- `stream()` segments pushed tokens into sentences with the blingfire sentence
  tokenizer and sends each finished sentence in order on one connection before
  `end_input()`, so audio starts while a reply is still being generated.
- Minimal example agent (`examples/agent.py`): text-only mode without a
  LiveKit server and documented live mode with an STT/LLM provider plugin of
  the user's choice. Live mode uses a module-level entrypoint, reads provider
  choices from `POLYGLOT_STT_PROVIDER` / `POLYGLOT_LLM_PROVIDER`, passes TTS
  options via `POLYGLOT_TTS_*`, and runs LiveKit's CLI in `dev` mode.
- `update_options()` changes language, voice, system or seed within a session.
- A reply carries on when the connection goes between two of its sentences.
- Text with no letter or digit is no longer sent, so an emoji or a lone
  ellipsis is not an error.
- `aclose()` closes the streams that are still open.
