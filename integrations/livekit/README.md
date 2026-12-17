# livekit-plugins-polyglot

A [LiveKit Agents](https://github.com/livekit/agents) TTS plugin for the
Polyglot TTS Lab streaming server. It implements
`livekit.agents.tts.TTS` with both `synthesize()` and `stream()` against the
server's `/v1/stream` WebSocket endpoint.

The server is a local or self-hosted TTS service for eight languages
(`pa`, `ta`, `bn`, `ur`, `fa`, `uk`, `vi`, `ro`) with preset voices only and
Perth-watermarked output. Requests are limited to 400 characters; the plugin
splits longer text into sequential requests.

**Tested with `livekit-agents` 1.8.13** (`livekit-agents>=1.8,<1.9`,
`livekit==1.2.1`).

## Installation

From this repository:

```bash
uv add ./integrations/livekit
```

or with pip:

```bash
pip install ./integrations/livekit
```

## Usage

Start a Polyglot TTS Lab server (`ptl serve` for the real engine or
`ptl serve --engine fake` for deterministic local development), then use the
plugin in an agent session:

```python
from livekit.agents import AgentSession
from livekit.plugins import polyglot

session = AgentSession(
    tts=polyglot.TTS(
        url="ws://127.0.0.1:8000",
        language="pa",
        voice_id="default",
        system="ft",
        seed=1337,
    ),
    # stt=..., llm=..., vad=... of your choice
)
```

Or synthesize directly:

```python
from livekit.agents import tts
from livekit.agents.types import APIConnectOptions
from livekit.plugins import polyglot

service = polyglot.TTS(url="ws://127.0.0.1:8000", language="uk")

async with service.synthesize("Привіт світ", conn_options=APIConnectOptions()) as stream:
    frame = await stream.collect()

async with service.stream(conn_options=APIConnectOptions()) as stream:
    stream.push_text("Привіт ")
    stream.push_text("світ")
    stream.end_input()
    async for event in stream:
        ...
```

### Constructor options

| Argument | Default | Meaning |
|---|---|---|
| `url` | `ws://127.0.0.1:8000` | Server base URL; `ws://`, `wss://`, `http://`, `https://`, with or without `/v1/stream` |
| `language` | `pa` | One of `pa`, `ta`, `bn`, `ur`, `fa`, `uk`, `vi`, `ro`; regional tags such as `uk-UA` map to the language code |
| `voice_id` | `default` | Preset voice id on the server |
| `system` | `ft` | `ft` for the fine-tuned adapters, `base` for the base model |
| `seed` | `1337` | Sampling seed |

Properties: `sample_rate == 24000`, `num_channels == 1`,
`capabilities.streaming is True`, `capabilities.aligned_transcript is False`,
`model == "polyglot-tts-lab"`, `provider == "polyglot"`.

### Audio format

The server streams 24 kHz mono signed 16-bit little-endian PCM. The plugin
configures `AudioEmitter` with `mime_type="audio/pcm"`, `sample_rate=24000` and
`num_channels=1`, so binary chunks become `rtc.AudioFrame`s directly
(`frame.data` is an int16 memoryview, 2 bytes per sample). The emitter groups
audio into 200 ms frames (with smaller progressive frames while streaming) and
marks the final frame of a segment with `is_final=True`. The server provides no
word timestamps or aligned transcripts.

### Cancellation

Closing a `ChunkedStream` or `SynthesizeStream` cancels its task. The plugin
sends `{"type": "cancel", "request_id": ...}` for the active request when one
is in flight, closes its WebSocket, and treats the server's `cancelled`
acknowledgement as a clean stop rather than an error.

### Errors

Server error messages become LiveKit `APIError`s with a `retryable` flag:

| Server error | Retryable | Meaning |
|---|---|---|
| `unknown_voice` | no | The voice id is not on the server |
| `unsupported_language` | no | The language is not one of the eight |
| `text_too_long` | no | A request exceeded 400 characters (long input is split beforehand) |
| `busy` | yes | Another request is active on the connection |
| `internal` | yes | Other server-side failures |
| `cancelled` | n/a | Clean cancellation acknowledgement, not an error |

Connection failures and timeouts raise `APIConnectionError` /
`APITimeoutError` (retryable). The base LiveKit stream classes emit `error`
events (`TTSError`) and retry retryable failures according to the
`APIConnectOptions` passed to `synthesize()` / `stream()`.

## Running the tests

The tests start the repository's fake-engine server in-process on an ephemeral
port and load no model weights:

```bash
uv run --project integrations/livekit pytest integrations/livekit -q
```

## Licence

Apache-2.0. See `LICENSE`.
