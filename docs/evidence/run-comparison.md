# What changed between the first and the final training run

There were two complete training runs of all eight languages, both on the same Mac: one in October, and one in December after a review of the whole code. This page compares the two and says how far the difference can be explained.

| | First run | Final run |
|---|---|---|
| Results | `results/first-run/` | `results/eval/` |
| Rule that ends speech | one sound repeated twice | one sound repeated twice, ignored in the first 15 speech tokens |

Both used the same 100 FLEURS test recordings per language, the same voice, the same seeds and the same Whisper large-v3 weights. **The final adapters haven't been measured with a gentler stop rule in all languages yet.** So far there are only Ukrainian and Tamil, in `results/eval-repetition3/`, and [a limit of three repeats was chosen](stop-rule.md). When all eight are measured with it, a third column belongs here.

## Error rates

Character error rate of a speech recogniser on the speech, first run → final run. Lower is better.

| Language | Real recordings | Base model | Fine-tuned |
|---|---|---|---|
| pa | 0.398 → 0.348 | 0.893 → 0.887 | 0.354 → 0.339 |
| ta | 0.107 → 0.210 | 1.082 → 0.957 | 0.361 → 0.239 |
| bn | 0.276 → 0.276 | 0.883 → 0.893 | 0.406 → 0.361 |
| ur | 0.070 → 0.069 | 0.754 → 0.784 | 0.150 → 0.154 |
| fa | 0.126 → 0.081 | 0.569 → 0.566 | 0.219 → 0.221 |
| uk | 0.021 → 0.021 | 0.473 → 0.347 | 0.179 → 0.181 |
| vi | 0.038 → 0.038 | 1.020 → 0.845 | 0.353 → 0.137 |
| ro | 0.036 → 0.036 | 0.430 → 0.397 | 0.423 → 0.228 |
| **Mean** | 0.134 → 0.135 | 0.763 → 0.710 | 0.306 → 0.232 |

95% intervals of the fine-tuned error rate:

| Language | First run | Final run | Apart? |
|---|---|---|---|
| pa | 0.316 to 0.392 | 0.306 to 0.377 | no |
| ta | 0.301 to 0.423 | 0.187 to 0.291 | yes |
| bn | 0.366 to 0.448 | 0.321 to 0.403 | no |
| ur | 0.114 to 0.191 | 0.107 to 0.206 | no |
| fa | 0.170 to 0.275 | 0.174 to 0.271 | no |
| uk | 0.126 to 0.233 | 0.130 to 0.234 | no |
| vi | 0.283 to 0.431 | 0.098 to 0.182 | yes |
| ro | 0.340 to 0.498 | 0.167 to 0.292 | yes |

So the second run was a clear step forward for Vietnamese and Romanian. Tamil's gain is large too, but its scores have a problem of their own, described below. The other five didn't change by more than chance would explain.

## Clips that are too short

Out of 100 clips, first run → final run. "Cut short" means under 60% of the length of the real recording.

| Language | Base, cut short | Fine-tuned, cut short | Base, under 1 s | Fine-tuned, under 1 s |
|---|---|---|---|---|
| pa | 49 → 45 | 23 → 25 | 6 → 7 | 2 → 3 |
| ta | 52 → 43 | 37 → 25 | 9 → 1 | 13 → 0 |
| bn | 60 → 60 | 60 → 58 | 4 → 10 | 10 → 0 |
| ur | 63 → 60 | 9 → 12 | 8 → 7 | 5 → 1 |
| fa | 85 → 89 | 59 → 59 | 10 → 10 | 3 → 2 |
| uk | 54 → 36 | 22 → 27 | 3 → 3 | 5 → 0 |
| vi | 78 → 71 | 77 → 66 | 12 → 10 | 35 → 2 |
| ro | 45 → 39 | 53 → 24 | 5 → 3 | 42 → 6 |

Fine-tuned speech that stops almost at once went from 115 clips in 800 to 14. Speech that is cut off later is still common, in both models. That is what the stop rule is about.

## Why the numbers moved

The base model's weights are the same in both runs, and so are the real recordings. Where their numbers move, the cause is the text, the speaking code or the scoring, not the training. Four things changed there:

- **Text.** The model now gets capitals and punctuation. Before, it got lower-case text without any.
- **Stopping.** A repeated sound no longer ends speech in the first 15 speech tokens (0.6 seconds).
- **Recogniser settings.** Whisper now tries again when its own transcript looks wrong.
- **Text cleaning before scoring.** Persian and Urdu vowel marks and different digit characters no longer count as errors.

The adapters changed as well. [`docs/training.md`](../training.md) lists the training faults that were fixed. All of this went in together, so no single cause can be given a share of the gain. Per language:

- **Vietnamese.** Clips under a second fell from 35 to 2, which goes with the lower error rate. The training source is the same.
- **Romanian.** Trained on Common Voice first and on FLEURS the second time. Clips under a second fell from 42 to 6.
- **Tamil.** Clips under a second fell from 13 to 0. How much better it really is can't be said until the scoring problem is fixed.
- **Bengali.** A smaller gain, inside the intervals. More than half of its clips are still cut short.
- **Punjabi, Urdu, Persian, Ukrainian.** No real change.

## Two warnings about the recogniser

**Tamil's scores in the final run are not reliable.** The real Tamil recordings are the same files in both runs, but their error rate doubled, from 0.107 to 0.210. 13 of the 100 recordings changed by more than 0.1, all for the worse, and some transcripts now contain letters from other scripts. Whisper tries again with random choices when a transcript is too repetitive, which it measures by how well the text compresses. Its limit is 2.4. Correct Tamil often compresses better than that: 20 of the 100 test sentences are over the limit as written, and none in the other seven languages. This affects base and fine-tuned speech as well. Trying again did help elsewhere: 8 real Punjabi recordings that had been transcribed badly are now better.

**Punjabi's error rate says little about how good the speech is.** Fine-tuned Punjabi (0.339) scores slightly better than real recordings of people (0.348). That doesn't mean it sounds better than people. Whisper is weak in Punjabi, so its own mistakes hide most of the difference. Bengali has the same problem to a lesser degree (0.276 for real recordings). Ratings by native speakers are needed there.
