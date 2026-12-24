# Training the adapters

Eight small adapters teach Chatterbox-Multilingual V3 one new language each. All eight published adapters were trained on one MacBook Pro (Apple M5, 32 GB). This page says what was trained, with which data and settings, and what went wrong on the way.

Numbers about the runs come from [`docs/evidence/training-runs.json`](evidence/training-runs.json), which was taken from the training logs, the adapters' `meta.json` files and the data lists. The settings are in [`docs/evidence/training-configs/`](evidence/training-configs/README.md). How the speech scores is in [`results/REPORT.md`](../results/REPORT.md) and [`docs/evidence/run-comparison.md`](evidence/run-comparison.md).

## What is trained

- A LoRA on the attention layers of the text-to-token model (rank 32, alpha 64, dropout 0.05, on `q_proj`, `k_proj`, `v_proj` and `o_proj`).
- The rows for new letters and for the new language in the text embedding and the text output layer. They start as copies of related letters, not as random numbers.

Everything else stays as published: the voice encoder, the vocoder, the speech embeddings and every original text row. The trainer checks after each step that the original rows haven't moved, and that held at every step of all eight runs.

## Data

Three hours of speech per language, from one source each.

| Language | Source | Training clips | Hours | Validation clips |
|---|---|---|---|---|
| pa | FLEURS train | 1064 | 3.00 | 30 |
| ta | FLEURS train | 1000 | 3.00 | 33 |
| bn | FLEURS train | 1010 | 3.00 | 45 |
| ur | FLEURS train | 1053 | 3.00 | 33 |
| fa | FLEURS train | 963 | 3.00 | 41 |
| uk | Common Voice 27.0 | 2374 | 3.00 | 48 |
| vi | FLEURS train | 1086 | 3.00 | 53 |
| ro | FLEURS train | 969 | 3.00 | 45 |

The test sentences also come from FLEURS. For the seven languages trained on FLEURS, the training speech is therefore the same kind of read speech as the test, which makes their results look better than they would on other text. Only Ukrainian is tested on a different source. No test sentence is in any training or validation set; `ptl data leakage-check` verifies that.

## The runs

Batch size 8, learning rate 1e-4 (1e-3 for the new rows), 32-bit floats, seed 1337, at most 2500 steps. Every 250 steps the loss was measured on the validation clips, and the adapter with the lowest loss was kept.

| Language | Step kept | Last step | Validation loss | Hours spent in steps |
|---|---|---|---|---|
| pa | 750 | 1750 | 3.789 | 3.2 |
| ta | 1000 | 2000 | 3.718 | 3.8 |
| bn | 1000 | 2000 | 3.875 | 3.7 |
| ur | 1000 | 2000 | 3.548 | 3.7 |
| fa | 1000 | 2000 | 3.469 | 3.6 |
| uk | 1500 | 2500 | 2.972 | 2.3 |
| vi | 1500 | 2500 | 3.258 | 4.6 |
| ro | 750 | 1766 | 3.072 | 3.2 |

The hours leave out validation and saving. The Mac was in use for other work at times, so they aren't a speed test.

In every language the validation loss stopped falling between steps 750 and 1500 and then rose. With three hours of speech, more steps make the adapter fit its training clips and nothing else. Early stopping (no better loss in 4 checks, never before step 1000) was added after the Ukrainian and Romanian runs had started, so those two ended without it. The rule would have ended them within 16 steps of where they did.

## What is checked first

`ptl train` and `ptl train precompute` check their input before they load the speech model: the settings file, the model config, the device and every manifest line. Training also checks the tokenizer folder, that its output folders can be written to, and that there is a run to resume. Anything wrong ends the command with a message that names the option and, for a manifest, the file and line.

Rebuilding the cache deletes its folder first. If that folder holds anything other than cache files, the command stops and deletes nothing.

## Why 32-bit floats

16-bit training (bf16) is faster, so both were run for 300 steps on Punjabi with everything else equal.

| Precision | Seconds per step | Validation loss at step 300 |
|---|---|---|
| 32-bit | 6.39 | 3.906 |
| bf16 | 4.48 | 3.995 |

bf16 was 1.43 times as fast, but its loss was 2.28% higher. The limit set beforehand was 2%, so the adapters were trained with 32-bit floats. This is one language and one seed.

## Keeping memory under control

The first long runs failed because the Mac ran out of memory. The model itself needs little: at most 4.9 GB in any final run. The rest was the Metal allocator, which keeps buffers for every batch shape it has seen, and speech clips come in many lengths. Four changes fixed it:

- Clips of similar length are batched together, with a limit of 4500 tokens per batch.
- Batches are padded to a few fixed sizes, so shapes repeat.
- The cache is emptied every 50 steps, and whenever Metal holds more than 12 GB after a step.
- Gradient checkpointing trades some speed for memory.

In the final runs, Metal never held more than 14.3 GB.

## What went wrong

**One start token instead of two.** When the base model speaks, it is given its start token twice. At one point the training code gave it once. The loss looked normal, because training was consistent with itself, but speech often stopped at once, and the first Ukrainian adapter trained that way was clearly worse than the one before it. That adapter's result file was overwritten, so there is no figure here. Training now uses the same layout as speaking: two start tokens, both at position 0, and no loss on the first. `tests/train/test_inference_layout.py` keeps it that way. All eight published adapters were trained after this fix.

**The last adapter instead of the best.** After training, the final weights overwrote the best ones. As the validation loss rises again towards the end, that meant keeping a worse adapter. Only the best one is saved now.

**Text without capitals and punctuation.** FLEURS has two text columns, and the first run used the simplified one. The model now gets text as people write it, in training and when it speaks.

**Dropout while speaking.** The adapter's dropout stayed on when speech was generated, so parts of what it had learned were switched off at random.

**Padding the model could see.** In a batch, shorter sentences are filled up to the longest one. In the first run the model could attend to that filling. It is masked now.

**Validation sentences that were also in training.** FLEURS has several speakers per sentence, and the first split could put the same sentence on both sides. FLEURS is split by sentence now.

**Romanian on Common Voice.** Three hours of it changed the error rate from 0.430 to 0.424 in the first run, which is nothing, and 42 of 100 clips were under a second. Its training sentences averaged 44 characters and the test sentences 145. It also mixed two spellings of ș and ț. Romanian moved to FLEURS (122 characters on average) with one spelling. Short sentences can't be the whole reason: Ukrainian's average 43 characters too, and Ukrainian improved a lot.

## What these runs don't show

- Each adapter was trained once, with one seed.
- The validation sets are small (30 to 53 clips), and in seven languages they differ from the first run's, as does the text. Validation losses can't be compared between the two runs.
- Several of the fixes above went in together. Their separate effects weren't measured.
