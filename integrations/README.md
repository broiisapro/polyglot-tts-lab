# Integrations

Voice-agent framework integrations for the Polyglot TTS Lab streaming server
(`ptl serve`, WebSocket `/v1/stream`).

| Directory | Package | Framework | Notes |
|---|---|---|---|
| `integrations/pipecat/` | `pipecat-polyglot-tts` | Pipecat 1.18.x | Own package environment (`uv run --project integrations/pipecat`); tested with `pipecat-ai==1.18.0` |
| `integrations/livekit/` | `livekit-plugins-polyglot` | LiveKit Agents 1.8.x | Own package environment (`uv run --project integrations/livekit`); tested with `livekit-agents==1.8.13` |
| `integrations/conformance/` | shared conformance tests | both plugins | Protocol checks both plugins run inside their test commands; also runnable standalone with `uv run pytest integrations/conformance -q` |

The plugin packages have no runtime dependency on the server package; they
only speak the `/v1/stream` protocol documented in `docs/integrations.md`.

## Start a server

From the repository root, start either the real engine (needs the model
weights and fine-tuned adapters) or the deterministic fake engine:

```bash
# real engine on port 8000
uv run ptl serve --host 127.0.0.1 --port 8000

# fake engine on port 8000 (no model weights; same wire protocol)
uv run ptl serve --engine fake --host 127.0.0.1 --port 8000
```

Leave the server running in its terminal, then run the commands below from the
repository root in another terminal.

## Pipecat: run the example against the server

Text in → `PolyglotTTSService` → audio out, in a Pipecat pipeline. The
`--text-only-check` mode counts the audio frames that arrive and prints the
count line followed by the exact final line `PIPECAT OK frames>0`:

```bash
uv run --project integrations/pipecat python integrations/pipecat/examples/foundational.py \
    --text-only-check --url ws://127.0.0.1:8000 --language pa
```

Example output:

```text
PIPECAT OK frames=1
PIPECAT OK frames>0
```

Default mode writes the synthesised sentence to a 24 kHz mono WAV file:

```bash
uv run --project integrations/pipecat python integrations/pipecat/examples/foundational.py \
    --url ws://127.0.0.1:8000 --language uk --text "Привіт світ." --out pipecat-uk.wav
```

Package tests:

```bash
uv run --project integrations/pipecat pytest integrations/pipecat
```

## LiveKit Agents: run the example agent against the server

Text-only mode (no LiveKit server needed) streams text through
`livekit.plugins.polyglot.TTS`'s `SynthesizeStream` and writes a 24 kHz mono
WAV file:

```bash
uv run --project integrations/livekit python integrations/livekit/examples/agent.py \
    --text-only --url ws://127.0.0.1:8000 --language pa \
    --text "ਸਤ ਸ੍ਰੀ ਅਕਾਲ।" --out livekit-pa.wav
```

Example output:

```text
wrote livekit-pa.wav frames=6 seconds=0.440
```

`--live` mode (real LiveKit server plus an STT/LLM provider plugin of your
choice installed in your own environment) is documented in
`integrations/livekit/README.md`.

Package tests:

```bash
uv run --project integrations/livekit pytest integrations/livekit -q
```

## Environment notes

- Each plugin package has its own `pyproject.toml`, `uv.lock` and `.venv`, so
  the test commands above resolve the tested framework version without touching
  the root lockfile.
- `pipecat-ai` 1.18.0 requires `soundfile>=0.13.1,<0.14` while the root project
  requires `soundfile>=0.14`; that is why `integrations/pipecat/` keeps its own
  environment. `livekit-agents` has no such conflict.
- Tests start the server's FastAPI app in-process on an ephemeral port with the
  fake engine and never load model weights.
