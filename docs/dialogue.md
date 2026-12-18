# Two-voice dialogue rendering (FR-2.5)

`ptl dialogue --script dialogue.yaml --out <dir>` (also available as
`ptl model dialogue`) renders a conversation between preset voices. It writes
one WAV per turn, a combined WAV with 300 ms silence gaps, and a JSON manifest.

## Script format

The script is a YAML mapping with a `turns` list. Each turn has:

| Field | Required | Meaning |
|---|---|---|
| `voice` (or `voice_id`) | yes | Preset voice id from `voices/registry.yaml` |
| `language` | yes | One of `pa`, `ta`, `bn`, `ur`, `fa`, `uk`, `vi`, `ro` |
| `text` | yes | Sentence to speak (non-empty) |
| `seed` | no | Sampling seed, default `1337` |
| `system` | no | `base` or `ft`, default `ft` |

Top-level `title` and `description` are optional. Unknown fields are rejected;
there is no field or option for reference audio, because voices are looked up
in the preset registry only. An unknown voice fails before anything is
synthesized and the CLI reports `unknown_voice`.

Example `dialogue.yaml`:

```yaml
title: Two-voice greeting
turns:
  - voice: default
    language: pa
    text: "ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?"
    seed: 1337
  - voice: owner
    language: pa
    text: "ਮੈਂ ਠੀਕ ਹਾਂ, ਧੰਨਵਾਦ।"
    seed: 1338
  - voice: default
    language: pa
    text: "ਫਿਰ ਮਿਲਾਂਗੇ।"
```

`default` is the bundled Chatterbox conditioning. `owner` is the optional
second preset voice: record a consenting ~10 second clip to `voices/owner.wav`,
add the `owner` entry to `voices/registry.yaml` (the commented example there
shows the schema and consent sentence), then `voice: owner` works in scripts.
Until then, use `default` for all turns or register your own preset.

## Running

```bash
ptl dialogue --script dialogue.yaml --out artifacts/dialogue
# or while the root alias is being wired:
ptl model dialogue --script dialogue.yaml --out artifacts/dialogue
```

Options:

- `--engine chatterbox|fake` (default `chatterbox`): `fake` renders the
  deterministic tones without model weights, useful for checking a script.
Voices are always resolved from the repository `voices/registry.yaml`; there is
no CLI option to point at a different registry YAML. Register a consenting
recording in that file (`source: recording`, its `audio` path and the written
`consent` text) to make it available.
- `--gap-ms N`: silence between turns in milliseconds (default `300`).

On success the command prints:

```
DIALOGUE OK turns=3 duration_s=... out=artifacts/dialogue
```

## Outputs

| File | Contents |
|---|---|
| `turn_001.wav`, `turn_002.wav`, ... | One 16-bit PCM WAV per turn, in script order |
| `dialogue.wav` | All turns concatenated with `gap_ms` of silence (300 ms = 7200 samples at 24 kHz) between turns |
| `manifest.json` | Schema version, sample rate, gap, per-turn start/end/duration, voice, language, text, system, seed, audio filename, and combined duration/n_turns |

The manifest is validated with Pydantic before writing; turn `index` starts at
0 and `audio` paths are relative to the output directory. Every turn must use
the same sample rate as the first turn.
