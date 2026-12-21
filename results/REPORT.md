# Polyglot TTS Lab — Results

Scores are corpus-level CER/WER of a forced-language Whisper-large-v3 round trip on the 100-utterance FLEURS subset per language, with a seeded 95 % bootstrap CI over utterances. The ground-truth row is Whisper on the real FLEURS recordings: it is the floor, and a fine-tuned CER below it is flagged as suspicious because it usually means a normalisation or language-forcing bug.

## Evaluation

| Language | Train source | GT CER | Base CER | FT CER | CER change | SIM-WavLM | SIM-ECAPA | UTMOS | Flags |
|---|---|---|---|---|---|---|---|---|---|
| pa | fleurs-train | 0.348 | 0.887 | 0.339 | -61.8% | 0.651 → 0.628 | 0.358 → 0.455 | 3.72 → 3.79 | suspicious |
| ta | fleurs-train | 0.210 | 0.957 | 0.239 | -75.1% | 0.667 → 0.613 | 0.383 → 0.454 | 3.84 → 3.23 |  |
| bn | fleurs-train | 0.276 | 0.893 | 0.361 | -59.6% | 0.655 → 0.623 | 0.372 → 0.446 | 3.85 → 3.90 |  |
| ur | fleurs-train | 0.069 | 0.784 | 0.154 | -80.3% | 0.686 → 0.640 | 0.443 → 0.447 | 3.71 → 3.82 |  |
| fa | fleurs-train | 0.081 | 0.566 | 0.221 | -60.9% | 0.683 → 0.719 | 0.447 → 0.553 | 3.67 → 3.93 |  |
| uk | cv-scs-27.0 | 0.021 | 0.347 | 0.181 | -47.9% | 0.666 → 0.677 | 0.445 → 0.482 | 3.69 → 3.79 |  |
| vi | fleurs-train | 0.038 | 0.845 | 0.137 | -83.8% | 0.771 → 0.637 | 0.481 → 0.454 | 4.02 → 3.30 |  |
| ro | fleurs-train | 0.036 | 0.397 | 0.228 | -42.5% | 0.682 → 0.662 | 0.461 → 0.477 | 3.81 → 3.81 |  |
| **Average (8)** | | 0.135 | 0.710 | 0.232 | -67.2% | 0.683 → 0.650 | 0.424 → 0.471 | 3.79 → 3.70 | |

Languages with `fleurs-train` trained in-domain on the same corpus as the evaluation set. FLEURS has no speaker ids, so each FLEURS clip is treated as its own hashed speaker and FLEURS-trained speakers may appear in both splits; Common Voice speaker-disjointness applies only to `cv-scs-27.0` languages.

SIM-WavLM and SIM-ECAPA are cosine similarities against the voice's anchor clip, where the anchor is itself base-model output; they are not directly comparable with Seed-TTS-eval's SIM.

UTMOS (`utmos22_strong`) was trained on English speech; the numbers above are relative base-vs-fine-tuned proxies, not absolute MOS.

## Short outputs

Counts of unpadded outputs shorter than 0.100 s per system.

| Language | GT | Base | FT |
|---|---|---|---|
| pa | 0 | 7 | 3 |
| ta | 0 | 1 | 0 |
| bn | 0 | 10 | 0 |
| ur | 0 | 7 | 1 |
| fa | 0 | 10 | 2 |
| uk | 0 | 3 | 0 |
| vi | 0 | 10 | 2 |
| ro | 0 | 3 | 6 |

MOS pending (no `results/mos/<code>.json` files yet).

## Benchmarks

Apple M5 (macOS 27.3, 32 GB, 10 GPU cores), torch 2.6.0, device mps, engine chatterbox, system ft.

| Concurrency | Requests | Errors | TTFA p50 (ms) | TTFA p95 (ms) | RTF p50 | RTF p95 | Audio s/s |
|---|---|---|---|---|---|---|---|
| 1 | 32 | 0 | 3429.0 | 3663.4 | 3.23 | 3.97 | 0.30 |
| 4 | 32 | 0 | 43355.0 | 49615.3 | 11.57 | 20.40 | 0.33 |
| 16 | 32 | 0 | 197966.5 | 218455.2 | 39.54 | 82.25 | 0.32 |

Streamed watermark detection rate: 1.00

## Provenance

- Base model: ResembleAI/chatterbox @ `5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18` (t3 v3)
- ASR: `mlx` `mlx-community/whisper-large-v3-mlx` @ `49e6aa286ad60c14352c404340ded53710378a11` (language forced per language)
- SIM-WavLM: `microsoft/wavlm-base-plus-sv` @ `feb593a6c23c1cc3d9510425c29b0a14d2b07b1e`
- SIM-ECAPA: `speechbrain/spkrec-ecapa-voxceleb` @ `0f99f2d0ebe89ac095bcc5903c4dd8f72b367286`
- UTMOS: `tarepan/SpeechMOS:v1.2.0`
- Git SHA: `b470e724f60bbaa11e1c2204101786c49a25b5de`, `e8884bef13900ffbefe6933230fff33670ec17d8`
