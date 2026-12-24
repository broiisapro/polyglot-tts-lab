# pipecat-polyglot-tts

A [Pipecat](https://github.com/pipecat-ai/pipecat) community integration for
the Polyglot TTS Lab streaming server. `PolyglotTTSService` connects to the
server's `/v1/stream` WebSocket endpoint and streams 24 kHz mono PCM16LE audio
into a Pipecat pipeline as `TTSAudioRawFrame`s.

The server is a local or self-hosted TTS service for eight languages
(`pa`, `ta`, `bn`, `ur`, `fa`, `uk`, `vi`, `ro`) with preset voices only and
Perth-watermarked output. It accepts text of up to 400 characters per request.

**Tested with Pipecat 1.18.0** (`pipecat-ai>=1.18,<1.19`).

## Installation

From this repository:

```bash
uv add ./integrations/pipecat
```

or with pip:

```bash
pip install ./integrations/pipecat
```

The package depends on `pipecat-ai>=1.18,<1.19` and `websockets>=13.1`.

## Usage

Start a Polyglot TTS Lab server, for example the real engine:

```bash
ptl serve --host 127.0.0.1 --port 8000
```

or the deterministic fake engine for local development:

```bash
ptl serve --engine fake --host 127.0.0.1 --port 8000
```

Then add the service to a Pipecat pipeline:

```python
from pipecat.pipeline.pipeline import Pipeline
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language

from pipecat_polyglot_tts import PolyglotTTSService

tts = PolyglotTTSService(
    url="ws://127.0.0.1:8000",
    settings=PolyglotTTSService.Settings(
        voice="default",
        language=Language.PA,
        system="ft",
        seed=1337,
    ),
)

pipeline = Pipeline([..., tts, ...])
```

`url` accepts `ws://`, `wss://`, `http://` and `https://` bases, with or
without the `/v1/stream` path.

### Settings

`PolyglotTTSService.Settings` extends Pipecat's `TTSSettings`:

| Field | Default | Meaning |
|---|---|---|
| `model` | `polyglot-tts-lab` | Model identifier reported in metrics |
| `voice` | `default` | Preset voice id (the server has no voice cloning or audio input) |
| `language` | `pa` | One of `pa`, `ta`, `bn`, `ur`, `fa`, `uk`, `vi`, `ro` |
| `system` | `ft` | `ft` for the fine-tuned adapters, `base` for the base model |
| `seed` | `1337` | Sampling seed |

All fields can be changed at runtime with
`TTSUpdateSettingsFrame(delta=PolyglotTTSService.Settings(...))`; changes take
effect on the next synthesis request. `language_to_service_language` maps
Pipecat `Language` members such as `Language.UK_UA` or `Language.PA_IN` to the
server's two-letter codes.

### Audio and sample rate

The server streams 24 kHz mono signed 16-bit little-endian PCM and announces
the rate in its `start` message. The service tags each `TTSAudioRawFrame` with
the announced rate; Pipecat's `TTSService` resamples it to the pipeline's
output sample rate when they differ. Word or character timestamps are not
available from the server.

### Interruption

When a TTS audio context is interrupted, the service sends
`{"type": "cancel", "request_id": ...}` for the active request, drops late
audio chunks for it, and ignores the server's `cancelled` acknowledgement. The
WebSocket connection stays open for the next request. Because the server
handles one active request per connection, sentences in a turn are sent one
after another.

### Text with nothing to say

Text with no letter or digit, such as an emoji or a lone ellipsis, is not sent
to the server and is not an error.

### Errors

Server error codes are surfaced as Pipecat `ErrorFrame`s (pushed upstream) and
close the affected audio context with `TTSStoppedFrame`:

| Server error | Meaning |
|---|---|
| `unknown_voice` | The configured voice id is not on the server |
| `unsupported_language` | The configured language is not one of the eight |
| `text_too_long` | A request exceeded 400 characters |
| `nothing_to_say` | No letter or digit to speak (such text is not sent) |
| `busy` | Another request is already active on the connection |
| `internal` | Other server-side validation or request failures |
| `cancelled` | Expected acknowledgement of a client cancel (not an error frame) |

A dropped connection is reopened at once or, if the server is away, by the next
request, so a server restart does not end the session. A request cut off before
any audio is sent once more; one cut off later is reported as an `ErrorFrame`
and not repeated. So is a server that sends nothing for 30 seconds, after which
the service takes a new connection. Connection failures are reported as `ErrorFrame`s, and
Pipecat marks a service unusable after three replies in a row without audio.

## Foundational example

`examples/foundational.py` is a single-file text-in to TTS to audio-out
pipeline, in Pipecat's foundational-example style. Start a server (`ptl serve`
or `ptl serve --engine fake`), then run:

```bash
# text-only check: runs the pipeline, counts audio frames and exits 0
python integrations/pipecat/examples/foundational.py --text-only-check

# default mode: synthesise one sentence and write a 24 kHz mono WAV
python integrations/pipecat/examples/foundational.py \
    --language pa --text "ਸਤ ਸ੍ਰੀ ਅਕਾਲ।" --out out.wav
```

From this repository without installing the package globally:

```bash
uv run --project integrations/pipecat python integrations/pipecat/examples/foundational.py --text-only-check
```

Check mode prints the frame count and then the final line, for example:

```text
PIPECAT OK frames=1
PIPECAT OK frames>0
```

Options: `--url` (default `ws://127.0.0.1:8000`), `--language` (default `pa`),
`--voice` (default `default`), `--system` (`ft` or `base`), `--seed`, `--text`,
`--out`, `--timeout` (default 120 s). The example writes the received
`TTSAudioRawFrame` audio to a WAV file rather than opening an audio device, so
it runs on headless machines without extra dependencies; in a real Pipecat
pipeline the same service feeds any output transport.

## Running the tests

The tests start the repository's fake-engine server in-process on an ephemeral
port and load no model weights:

```bash
uv run --project integrations/pipecat pytest integrations/pipecat
```

## Licence

BSD-2-Clause. See `LICENSE`.
