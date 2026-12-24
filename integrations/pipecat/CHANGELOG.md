# Changelog

## 0.1.0

- Initial release: `PolyglotTTSService(WebsocketTTSService)` and
  `PolyglotTTSSettings` for Pipecat 1.18.x, streaming from the Polyglot TTS Lab
  `/v1/stream` WebSocket endpoint.
- Streaming `TTSAudioRawFrame`s at the server-announced sample rate (Pipecat
  resamples to the pipeline rate), runtime settings, interruption with
  `{"type": "cancel"}` and dropped in-flight audio, error mapping, and
  reconnection.
- Single-file foundational example (`examples/foundational.py`) with
  `--text-only-check` (`PIPECAT OK frames=<n>` / `PIPECAT OK frames>0`) and WAV
  output mode.
- A server restart or a dropped connection no longer ends the session: the next
  request reconnects, and a request cut off before any audio is sent again.
- A reply cut off part way is reported as an error, as is a server that sends
  nothing for 30 seconds; the reply ends either way.
- Text with no letter or digit is no longer sent, so an emoji or a lone
  ellipsis is not an error.
