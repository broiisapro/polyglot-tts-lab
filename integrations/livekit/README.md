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

`tts.update_options(language=..., voice_id=..., system=..., seed=...)` changes
these within a session, for the streams created afterwards. A reply already
being spoken does not change halfway.

Properties: `sample_rate == 24000`, `num_channels == 1`,
`capabilities.streaming is True`, `capabilities.aligned_transcript is False`,
`model == "polyglot-tts-lab"`, `provider == "polyglot"`.

### Streaming

`stream()` runs a sentence tokenizer (`tokenize.blingfire.SentenceTokenizer`,
which also handles danda terminators) over the pushed tokens. Each finished
sentence is sent to the server as soon as its boundary is detected, in order on
one WebSocket connection, while later text is still arriving; the remaining
text is flushed on the flush sentinel/`end_input()`. This matters because
LiveKit Agents 1.8's default TTS node only calls `end_input()` after the reply
has finished, and a `streaming=True` service bypasses LiveKit's sentence
`StreamAdapter`. The emitted audio stays a single stream segment with
`is_final=True` on the last frame.

If the connection has gone by the next sentence of a reply (the server
restarted, or closed it as idle), the plugin opens another and sends that
sentence. Audio already played is never requested again. Text with no letter or
digit, such as an emoji on its own, is not sent; a reply made only of such text
plays 10 ms of silence.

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
acknowledgement as a clean stop rather than an error. `await tts.aclose()`
closes every stream that is still open.

### Errors

Server error messages become LiveKit `APIError`s with a `retryable` flag:

| Server error | Retryable | Meaning |
|---|---|---|
| `unknown_voice` | no | The voice id is not on the server |
| `unsupported_language` | no | The language is not one of the eight |
| `text_too_long` | no | A request exceeded 400 characters (long input is split beforehand) |
| `nothing_to_say` | no | No letter or digit to speak (such text is not sent) |
| `busy` | yes | Another request is active on the connection |
| `internal` | yes | Other server-side failures |
| `cancelled` | n/a | Clean cancellation acknowledgement, not an error |

Connection failures and timeouts raise `APIConnectionError` /
`APITimeoutError` (retryable). The base LiveKit stream classes emit `error`
events (`TTSError`) and retry retryable failures according to the
`APIConnectOptions` passed to `synthesize()` / `stream()`.

## Example agent

`examples/agent.py` is a minimal local voice agent using the plugin.

### Text-only mode (no LiveKit server)

Streams text through the plugin's `SynthesizeStream` (the same path
`AgentSession` uses) and writes a 24 kHz mono WAV file:

```bash
ptl serve --engine fake --host 127.0.0.1 --port 8000   # or `ptl serve`

python integrations/livekit/examples/agent.py --text-only \
    --url ws://127.0.0.1:8000 --language pa \
    --text "ਸਤ ਸ੍ਰੀ ਅਕਾਲ।" --out agent.wav
```

From this repository without installing the package globally:

```bash
uv run --project integrations/livekit python integrations/livekit/examples/agent.py --text-only --url ws://127.0.0.1:8000
```

Options: `--url`, `--language`, `--voice`, `--system` (`ft`/`base`), `--seed`,
`--text` (defaults to a sample sentence for the language), `--out` (default
`livekit-agent.wav`), `--timeout`.

### Running with a real LiveKit server and an STT/LLM of your choice

The example's `--live` mode runs a module-level `AgentSession` entrypoint
through `livekit.agents.cli.run_app` in LiveKit's `dev` mode (the example sets
`sys.argv = [argv0, "dev"]` before calling the CLI). It does **not** add STT or
LLM dependencies to this package: install the LiveKit provider plugins you want
in your own environment.

1. Start a LiveKit server (for example `brew install livekit`,
   `livekit-server --dev`, which uses `devkey` / `secret` on
   `ws://localhost:7880`) or create a free LiveKit Cloud project.
2. Install provider plugins for the STT and LLM you want, for example with
   `uv add livekit-plugins-openai` (and any other provider package) in your
   application environment, and export their API keys.
3. Export the LiveKit connection variables:
   `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`.
4. Keep the Polyglot TTS server running (`ptl serve` on port 8000).
5. Export the provider plugin names and start the agent:

```bash
export POLYGLOT_STT_PROVIDER=openai
export POLYGLOT_LLM_PROVIDER=openai
python integrations/livekit/examples/agent.py --live \
    --url ws://127.0.0.1:8000 --language pa
```

`POLYGLOT_STT_PROVIDER NAME` imports `livekit.plugins.<NAME>.STT` and
`POLYGLOT_LLM_PROVIDER NAME` imports `livekit.plugins.<NAME>.LLM`; both are
constructed with their defaults (environment credentials). A non-streaming
STT (for example `openai`, Whisper) needs a VAD to stream speech recognition:
`POLYGLOT_VAD_PROVIDER NAME` imports `livekit.plugins.<NAME>.VAD` (for example
`silero` from `livekit-plugins-silero`); when unset, an installed silero
plugin is used, then the Silero VAD bundled with `livekit-agents`. If no VAD
can be created the worker reports that you should install a VAD plugin or use
a streaming STT. Streaming STT providers need no VAD configuration. The TTS
flags (`--url`, `--language`, `--voice`, `--system`, `--seed`) are passed to
the worker process through `POLYGLOT_TTS_URL`, `POLYGLOT_TTS_LANGUAGE`,
`POLYGLOT_TTS_VOICE`, `POLYGLOT_TTS_SYSTEM` and `POLYGLOT_TTS_SEED`. Join the
room with any LiveKit client or the Agents Playground to talk to the agent.

## Running the tests

The tests start the repository's fake-engine server in-process on an ephemeral
port and load no model weights:

```bash
uv run --project integrations/livekit pytest integrations/livekit -q
```

## Licence

Apache-2.0. See `LICENSE`.
