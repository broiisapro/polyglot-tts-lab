---
title: Polyglot TTS Lab
emoji: 🎙️
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 6.8.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
suggested_hardware: zero-a10g
---

# Polyglot TTS Lab — live ZeroGPU demo

A free Gradio demo of the Polyglot TTS Lab fine-tuned
Chatterbox-Multilingual V3 models, running on a Hugging Face **ZeroGPU**
Space: ZeroGPU is chosen in the Space hardware settings (the README suggests
`suggested_hardware: zero-a10g`); free personal accounts can host up to two
ZeroGPU Gradio Spaces.

- **Preset voices only:** the voice comes from the bundled preset registry
  (`voices/registry.yaml`, currently `default`). There is **no audio input
  component of any kind** — no upload, no microphone, no voice cloning.
- **Eight languages:** `pa`, `ta`, `bn`, `ur`, `fa`, `uk`, `vi`, `ro`.
- **300-character limit:** enforced server-side in the synthesis callback
  (the text box also carries the matching `max_length` hint).
- **Adapters loaded from the Hub:** the app resolves all eight adapters and the
  tokenizer through the `hf://` adapter loader
  (`polyglot_tts.model.adapters.resolve_adapter_source`, one
  `hf://<repo>/<lang>` source per language) and builds the synthesizer once at
  app startup (module import on a Space; before `launch()` locally), following
  the ZeroGPU pattern. Only synthesis runs inside the `@spaces.GPU(duration=60)`
  function (CUDA on ZeroGPU; CPU fallback locally). Text, language and voice
  are validated before the GPU function is called, so invalid or over-long
  requests never consume a GPU call.
- **Perth watermark on every output:** outputs from the fine-tuned synthesizer
  are Perth-watermarked; if a non-watermarked engine is injected (local
  checks/tests), the Space backend applies its watermarker before returning
  audio.
- **Disclaimer:** the UI shows a short research-demo disclaimer asking users
  not to use the audio for impersonation or misleading content.

## Adapter repository

By default the app looks for `<space-owner>/polyglot-tts-lab-adapters`, derived
from the `SPACE_ID` environment variable of the Space. Override it with Space
variables if the adapters live elsewhere:

| Variable | Meaning |
|---|---|
| `POLYGLOT_ADAPTERS_REPO` | Model repo id holding the eight adapters and `tokenizer/` (default `<space-owner>/polyglot-tts-lab-adapters`) |
| `POLYGLOT_ADAPTERS_REVISION` | Optional revision to append to every `hf://` source |

The base model weights (`ResembleAI/chatterbox` at the pinned revision) and
the adapters are downloaded on the first synthesis call, which therefore takes
longer than later requests.

## Local check and tests

With the repository environment (the fake engine, no model weights and no
network are used):

```bash
python space/app.py --check     # prints SPACE OK
uv run pytest space/tests -q    # Blocks graph, 300-char limit, languages, watermark
```

To run the UI locally on CPU with the real engine, set `POLYGLOT_ADAPTERS_REPO`
to the published adapters repo and run `python space/app.py --host 127.0.0.1
--port 7860` from a checkout with the model weights cached.

## Files

| File | Purpose |
|---|---|
| `app.py` | Gradio Blocks app, `@spaces.GPU` synthesis function, Hub adapter resolution, `--check` CLI |
| `requirements.txt` | Pinned Space requirements (`gradio==6.8.0`, `spaces==0.53.0`, pinned `polyglot-tts-lab` git commit) |
| `configs/` | Model and language configs shipped with the Space (`model.yaml`, `languages/*.yaml`) so the real engine never has to look them up in the repository checkout |
| `voices/registry.yaml` | Preset voice registry (no audio input or cloning path) |
| `tests/test_app.py` | Local tests for the graph, limits, languages and watermarking |

## Licence

MIT (the demo code); the base model and adapters carry their own model-card
terms.
