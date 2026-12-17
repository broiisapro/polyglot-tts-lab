# Changelog

## 0.1.0

- Initial release: `livekit.plugins.polyglot.TTS` (a `livekit.agents.tts.TTS`
  subclass with `streaming=True`) for LiveKit Agents 1.8.x, using the Polyglot
  TTS Lab `/v1/stream` WebSocket endpoint.
- `synthesize()` via `ChunkedStream` and `stream()` via `SynthesizeStream`,
  24 kHz mono `rtc.AudioFrame`s through `AudioEmitter`, 400-character request
  splitting, cancellation with a `cancel` message, and `APIError` mapping with
  retryable flags.
- Minimal example agent (`examples/agent.py`): text-only mode without a
  LiveKit server and documented live mode with an STT/LLM provider plugin of
  the user's choice.
