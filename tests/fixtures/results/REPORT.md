# Polyglot TTS Lab — Results

Scores are corpus-level CER/WER of a forced-language Whisper-large-v3 round trip on the 100-utterance FLEURS subset per language, with a seeded 95 % bootstrap CI over utterances. The ground-truth row is Whisper on the real FLEURS recordings: it is the floor, and a fine-tuned CER below it is flagged as suspicious because it usually means a normalisation or language-forcing bug.

## Evaluation

| Language | Train source | GT CER | Base CER | FT CER | CER change | SIM-WavLM | SIM-ECAPA | UTMOS | Flags |
|---|---|---|---|---|---|---|---|---|---|
| pa | fleurs-train | 0.100 | 0.900 | 0.160 | -82.2% | 0.600 → 0.760 | 0.280 → 0.400 | 2.00 → 2.90 |  |
| ta | fleurs-train | 0.110 | 0.880 | 0.175 | -80.1% | 0.605 → 0.770 | 0.285 → 0.410 | 2.02 → 2.93 |  |
| bn | fleurs-train | 0.120 | 0.860 | 0.190 | -77.9% | 0.610 → 0.780 | 0.290 → 0.420 | 2.04 → 2.96 |  |
| ur | fleurs-train | 0.130 | 0.840 | 0.205 | -75.6% | 0.615 → 0.790 | 0.295 → 0.430 | 2.06 → 2.99 |  |
| fa | fleurs-train | 0.140 | 0.820 | 0.220 | -73.2% | 0.620 → 0.800 | 0.300 → 0.440 | 2.08 → 3.02 |  |
| uk | cv-scs-27.0 | 0.150 | 0.800 | 0.235 | -70.6% | 0.625 → 0.810 | 0.305 → 0.450 | 2.10 → 3.05 |  |
| vi | cv-scs-27.0 | 0.160 | 0.780 | 0.250 | -67.9% | 0.630 → 0.820 | 0.310 → 0.460 | 2.12 → 3.08 |  |
| ro | cv-scs-27.0 | 0.170 | 0.760 | 0.265 | -65.1% | 0.635 → 0.830 | 0.315 → 0.470 | 2.14 → 3.11 |  |
| **Average (8)** | | 0.135 | 0.830 | 0.212 | -74.4% | 0.617 → 0.795 | 0.297 → 0.435 | 2.07 → 3.00 | |

Languages with `fleurs-train` trained in-domain on the same corpus as the evaluation set. FLEURS has no speaker ids, so each FLEURS clip is treated as its own hashed speaker and FLEURS-trained speakers may appear in both splits (D-41); Common Voice speaker-disjointness applies only to `cv-scs-27.0` languages.

SIM-WavLM and SIM-ECAPA are cosine similarities against the voice's anchor clip, where the anchor is itself base-model output; they are not directly comparable with Seed-TTS-eval's SIM.

UTMOS (`utmos22_strong`) was trained on English speech; the numbers above are relative base-vs-fine-tuned proxies, not absolute MOS.

MOS pending (no `results/mos/<code>.json` files yet).

## Benchmarks

Apple M5 (macOS 26.0, 32 GB), torch 2.6.0, device mps, engine pytorch-mps, system ft.

| Concurrency | Requests | Errors | TTFA p50 (ms) | TTFA p95 (ms) | RTF p50 | RTF p95 | Audio s/s |
|---|---|---|---|---|---|---|---|
| 1 | 32 | 0 | 620.0 | 700.0 | 0.74 | 0.81 | 13.50 |
| 4 | 32 | 0 | 810.0 | 980.0 | 0.88 | 1.02 | 11.40 |
| 16 | 32 | 0 | 2150.0 | 2800.0 | 2.10 | 2.60 | 4.80 |

Streamed watermark detection rate: 0.95

## Provenance

- Base model: ResembleAI/chatterbox @ `5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18` (t3 v3)
- ASR: `recorded` `synthetic` @ `n/a` (language forced per language)
- SIM-WavLM: `microsoft/wavlm-base-plus-sv` @ `feb593a6c23c1cc3d9510425c29b0a14d2b07b1e`
- SIM-ECAPA: `speechbrain/spkrec-ecapa-voxceleb` @ `0f99f2d0ebe89ac095bcc5903c4dd8f72b367286`
- UTMOS: `tarepan/SpeechMOS:v1.2.0`
- Git SHA: `fixture`
