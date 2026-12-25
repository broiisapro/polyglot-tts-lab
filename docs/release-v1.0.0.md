# Version 1.0.0

Version 1.0.0 is not released yet. This page says what it is, what it is not, and how to install and undo it, followed by the release checklist. The scores and timings are not repeated here: they are in [results/REPORT.md](../results/REPORT.md). The licence notes are a reading of the published terms, not legal advice.

## What version 1 does

- Speaks eight languages that the base model, Chatterbox-Multilingual V3, does not cover: Punjabi, Tamil, Bengali, Urdu, Persian, Ukrainian, Vietnamese and Romanian. Each has a small adapter of its own.
- Serves speech over HTTP and WebSocket, streaming it while it is being made, with a command-line client and a load benchmark.
- Measures the base model against the fine-tuned one on the same sentences, voice and seeds, and builds the report from the committed result files.
- Builds a static page to compare the two by ear, and blind rating pages for native listeners.
- Marks every output with the Perth watermark.
- Publishes the adapters with a model card, the licence notices and credit for the data.

The repository also holds [voice-agent plugins](integrations.md), [further evaluation tools](eval-rigour.md) and [dialogue rendering](dialogue.md). Their results belong to version 2.

## What it does not do

- Clone a voice. Nothing accepts audio as input.
- Run a public service. You run the server yourself; it has no sign-in, so keep it on your own machine (the default) unless you put something in front of it.
- Ship training data. No Common Voice audio is included or uploaded.
- Cover other languages, or speech that mixes in English, in its results.

## Known limits

- **Numbers written as digits** often come out garbled, because the training sentences had none. `spell_out_numbers: true` in [configs/model.yaml](../configs/model.yaml) writes them as words first. It is off by default and the published results do not use it.
- **First sound takes longer than the 0.8 s target,** and on the laptop measured, a long sentence can pause while it plays. See [latency](latency.md).
- **One voice.** It is the one that ships with the base model, and whose voice it is, is not documented.
- **No native speaker has checked it.** The scores come from a speech recogniser and automatic predictors, and no listener ratings have been collected. The code-switch sentences and the number rules have not been reviewed either.
- **Speech can stop before the sentence ends.** See the [comparison of stop rules](evidence/stop-rule.md).
- **Seven languages are tested on the corpus they were trained on** (FLEURS; Ukrainian uses Common Voice), which favours them. The report marks each one.
- **Measured on one machine,** an Apple M5 laptop. Other hardware is untested for speed, and the fine-tuned results were not repeated elsewhere.

## Install

You need Python 3.12 and [uv](https://docs.astral.sh/uv/), and several GB of disk for the model weights. The adapter commands work once the adapters are published.

```bash
git clone https://github.com/broiisapro/polyglot-tts-lab.git && cd polyglot-tts-lab
git checkout v1.0.0
uv sync --frozen --extra mlx
uv run ptl doctor                                  # last line "DOCTOR OK"
uv run ptl serve --adapter hf://broiisapro/polyglot-tts-lab-adapters/pa --port 8000
```

Then, in a second terminal:

```bash
uv run ptl say --text "ਸਤ ਸ੍ਰੀ ਅਕਾਲ" --lang pa --out /tmp/pa.wav
```

`--extra mlx` is for Apple silicon.

## Undo

Stop the server and delete the cloned folder, which holds the Python environment. Downloaded weights stay in the Hugging Face cache (`~/.cache/huggingface/hub`, the folders starting `models--`) and, after an evaluation, in `~/.cache/torch/hub`; delete them to get the disk space back. Nothing is installed system-wide.

To withdraw the release itself: make the adapter repository private on Hugging Face, and delete the GitHub release and its tag.

## Checklist

Checked on 24 December 2026 against `main` at `a0537a2`.

| Step | State | Evidence |
|---|---|---|
| Secret scan over the full history | Passed | Every push to `main` runs gitleaks over the whole history ([workflow](../.github/workflows/secrets.yml), [run for `a0537a2`](https://github.com/broiisapro/polyglot-tts-lab/actions/runs/51639033044)) |
| No Common Voice audio, `.env` or `data/` in history | Passed | `git log --remotes=origin --tags --name-only --format= -- data/ \| sort -u` lists only [data/eval/codeswitch](../data/eval/codeswitch). The only `.env` file is [.env.example](../.env.example). The only audio is [test fixtures](../tests/fixtures), none from Common Voice |
| Owner approves | Given, with two conditions | The repository is [public](https://github.com/broiisapro/polyglot-tts-lab). The release goes ahead once the final numbers are in and the final review has passed |
| GitHub Pages enabled | Passed | <https://broiisapro.github.io/polyglot-tts-lab/> answers. The grid's final content is open |
| Licences and credits | Checked | The sections below |
| Publish the adapters | Open | `uv run ptl publish-adapters --dry-run --out <dir>` shows the card, the licence file and the upload plan first. When `results/transcript-limit-224/` is there, the card gives the change in error rate under both transcript limits |
| Tag `v1.0.0` with release notes and the results table | Open | Waits for the final results |

## Models, data and voices

| What | Used for | Licence, at the source | What it asks of us |
|---|---|---|---|
| Chatterbox-Multilingual V3 ([model](https://huggingface.co/ResembleAI/chatterbox), [code](https://github.com/resemble-ai/chatterbox)) | Base model; the adapters, text rows and tokenizer build on it | MIT ([model card](https://huggingface.co/ResembleAI/chatterbox/blob/5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18/README.md), [notice](https://github.com/resemble-ai/chatterbox/blob/master/LICENSE)) | Keep the copyright and permission notice with copies. The upload carries it in `LICENSE`, and the card asks for the citation |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) | Training for `pa` `ta` `bn` `ur` `fa` `vi` `ro`; test sets for all eight | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Creator, licence link, source link, changes made, warranty notice, no suggestion of endorsement. All are in the card, with the [paper](https://arxiv.org/abs/2205.12446) |
| [FLoRes-101](https://huggingface.co/datasets/facebook/flores) | The sentences that FLEURS speakers read | CC BY-SA 4.0 | See "Open points". The card credits it |
| [Common Voice Scripted Speech 27.0, Ukrainian](https://mozilladatacollective.com/datasets/cmu5wgebl00d0nq07ktip1i6c) | Training for `uk` | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | No credit required. Downloading means agreeing not to re-host the data and not to identify speakers. Neither happens here; the card cites the [paper](https://aclanthology.org/2020.lrec-1.520/) |
| Whisper large-v3 ([OpenAI](https://huggingface.co/openai/whisper-large-v3), [MLX](https://huggingface.co/mlx-community/whisper-large-v3-mlx), [CTranslate2](https://huggingface.co/Systran/faster-whisper-large-v3)) | Transcribes speech for CER and WER | Apache 2.0, MIT, MIT | Nothing: only scores come out of it, and no weights are redistributed |
| [WavLM speaker model](https://huggingface.co/microsoft/wavlm-base-plus-sv) | Speaker similarity | [CC BY-SA 3.0](https://github.com/microsoft/UniSpeech/blob/main/LICENSE), the licence its model card links | Nothing for scores. The weights are not redistributed |
| [ECAPA speaker model](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) | Speaker similarity | Apache 2.0 | Nothing for scores |
| UTMOS ([loader](https://github.com/tarepan/SpeechMOS/blob/main/LICENSE), [model](https://github.com/sarulab-speech/UTMOS22/blob/master/LICENSE)) | Predicted naturalness | MIT | Nothing for scores |
| [Perth](https://github.com/resemble-ai/Perth/blob/master/LICENSE) | Watermark on every output | MIT | Installed from PyPI, not redistributed |
| AudioSeal ([code](https://github.com/facebookresearch/audioseal/blob/main/LICENSE), [weights](https://huggingface.co/facebook/audioseal)) | Watermark comparison, optional | MIT | Installed only with the `watermark` extra |
| Preset voice [`conds.pt`](https://huggingface.co/ResembleAI/chatterbox/tree/5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18) | The only voice speech is made with | MIT, as part of the model repository | The notice above. See "Open points" |
| Number rules from [CLDR 49.1](https://github.com/unicode-org/cldr/tree/release-49-1/common/rbnf), copied into [text/cldr](../src/polyglot_tts/text/cldr/README.md) | Writing numbers as words, off by default | [Unicode licence 3.0](../src/polyglot_tts/text/cldr/LICENSE) | Keep the notice with the files. It sits beside them |
| [Code-switch sentences](codeswitch-guidelines.md) | This project's own test set | CC BY 4.0 | Not part of the adapter upload |

### Credit for each language

The training source in [configs/languages](../configs/languages) matches the `source` recorded in the manifests each published adapter was trained on (matched by the hash in its `meta.json`): `fleurs-train` for `pa`, `ta`, `bn`, `ur`, `fa`, `vi` and `ro`, and `cv-scs-27.0` for `uk`. The model card is built from the same configuration, and [its tests](../tests/publish/test_publish.py) check the credit for both sources.

## Installed packages

All 272 name and version pairs in [uv.lock](../uv.lock) and the lock files of the [Pipecat](../integrations/pipecat/uv.lock) and [LiveKit](../integrations/livekit/uv.lock) packages were looked up on PyPI. Apart from the ones below, each declares MIT, BSD, Apache, ISC, PSF or a similarly permissive licence.

This repository contains none of these packages: `uv sync` downloads them from PyPI. The adapter upload contains no package at all, so none of these licences reaches the adapters.

| Package | Licence | Pulled in by | What it means here |
|---|---|---|---|
| [pykakasi](https://pypi.org/project/pykakasi/2.3.0/) | GPL 3.0 or later | `chatterbox-tts`, for Japanese | Installed by default. Chatterbox imports it only for Japanese text, which is not one of the eight languages. Anyone who ships an application with it inside must meet the GPL or leave it out |
| [soxr](https://pypi.org/project/soxr/1.1.0/) | LGPL 2.1 or later | `librosa` | Used as a separate library; replaceable |
| [num2words](https://pypi.org/project/num2words/0.5.14/) | LGPL | Pipecat package only | As above |
| [certifi](https://pypi.org/project/certifi/2026.7.22/), [orjson](https://pypi.org/project/orjson/3.13.0/), [pathspec](https://pypi.org/project/pathspec/1.1.1/), [tqdm](https://pypi.org/project/tqdm/4.70.1/), [datacollective](https://pypi.org/project/datacollective/0.6.4/) | MPL 2.0 (orjson and tqdm also MIT or Apache parts) | Networking, linting, progress bars; `mdc` extra | Copyleft covers only changes to their own files. None are changed |
| [pyaml](https://pypi.org/project/pyaml/26.7.0/) | WTFPL | A dependency of a dependency | Permissive |
| [livekit-local-inference](https://pypi.org/project/livekit-local-inference/0.3.2/) | Apache 2.0 code; its models under the LiveKit Model License | `integrations` extra, LiveKit package | The models may be used only with LiveKit Agents. This project does not call them |
| `nvidia-*` (CUDA libraries, for example [nvidia-cudnn-cu12](https://pypi.org/project/nvidia-cudnn-cu12/9.1.0.70/)) | NVIDIA proprietary | `torch` on Linux | Not installed on a Mac |

### Libraries inside the wheels

Some permissive packages ship compiled libraries with other licences:

- [av](https://pypi.org/project/av/19.0.1/) (BSD; needed by `faster-whisper`) includes FFmpeg with x264 and x265. The FFmpeg build calls itself LGPL 3 because [a patch](https://github.com/PyAV-Org/pyav-ffmpeg/blob/main/patches/ffmpeg.patch) takes the two off FFmpeg's GPL list, but [x264](https://code.videolan.org/videolan/x264/-/blob/master/COPYING) and [x265](https://bitbucket.org/multicoreware/x265_git/src/master/COPYING) are GPL 2. Treat that wheel as GPL when shipping it inside something else.
- [soundfile](https://pypi.org/project/soundfile/0.14.0/) (BSD) includes [libsndfile](https://github.com/libsndfile/libsndfile/blob/master/COPYING), LGPL 2.1.
- [numpy](https://pypi.org/project/numpy/1.26.4/) and [scipy](https://pypi.org/project/scipy/1.17.1/) (BSD) include GCC runtime libraries under the [GCC runtime exception](https://www.gnu.org/licenses/gcc-exception-3.1.html).

## What this means

- **The repository** can stay MIT: it holds no third-party package code. The CLDR rule files keep the Unicode licence. Its FLEURS sentences and clips stay CC BY 4.0, credited in [bench/ATTRIBUTION.txt](../bench/ATTRIBUTION.txt) and [tests/fixtures/ATTRIBUTION.txt](../tests/fixtures/ATTRIBUTION.txt).
- **The adapters** can be published under MIT with the base model's notice and the credits in the card. Nothing found here blocks publishing.

## Open points

- **FLEURS sentences come from FLoRes-101**, which is CC BY-SA 4.0, while FLEURS itself is published as CC BY 4.0. This project relies on the FLEURS terms and credits FLoRes too. The adapters hold weights, not sentences; whether training on a text passes on its share-alike terms is not settled law.
- **The preset voice's speaker is not documented.** The base model's card does not say whose voice `conds.pt` is or what they agreed to. It is covered by the model repository's MIT licence.
- **The site and rating pages** play or quote FLEURS material and need the licence and source links next to their credit before the final grid goes out.
