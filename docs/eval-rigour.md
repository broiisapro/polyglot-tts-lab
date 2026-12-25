# Evaluation rigour

This document records the scoring methods used by the evaluation harness beyond
the baseline FLEURS CER/WER pipeline.

## Text normalisation

`polyglot_tts.text.normalize.normalize_for_eval` is applied to both references
and hypotheses: NFC, lowercasing, Romanian cedilla-to-comma-below folding,
Arabic-form yeh/kaf mapping for Persian and Urdu, dropping Unicode format
characters (category `Cf`) except the Persian zero-width non-joiner, dropping
Arabic diacritics `U+064B`–`U+0652` and `U+0670` for Persian and Urdu, mapping
every Unicode decimal digit (`Nd`) to ASCII, folding curly apostrophes
(`’ ‘ ʼ`) to ASCII `'`, stripping punctuation/symbols while keeping intra-word
apostrophes, and collapsing whitespace.

### Reference-side impact of the expanded normaliser

The per-utterance rows in `results/eval/<code>.utts.jsonl` hold the transcripts,
so a change to the normaliser can be scored again without audio. On the 100
committed FLEURS references
per language, comparing the previous normaliser output with the expanded one:

| Language | References changed | Characters removed (old minus new) | CER between old and new normalised reference |
| --- | --- | --- | --- |
| pa | 0 | 0 | 0.000000 |
| ta | 0 | 0 | 0.000000 |
| bn | 2 | 1 | 0.000757 |
| ur | 12 | 20 | 0.001598 |
| fa | 19 | 7 | 0.005817 |
| uk | 0 | 0 | 0.000000 |
| vi | 0 | 0 | 0.000000 |
| ro | 0 | 0 | 0.000000 |

Manifests and test sets also store the normalised text as `text_norm`. The test
sets match the present normaliser. In the training sets, 8 of the 2374 Ukrainian
rows have the older form (a curly apostrophe). `ptl data leakage-check` normalises
both sides again, so this doesn't affect it.

## Numbers spoken from words

`ptl eval --spell-out-numbers` writes numbers as words before they are spoken,
for base and fine-tuned alike. Without the option, `spell_out_numbers` in the
model config decides, and `--no-spell-out-numbers` turns it off. Give `--out` as
well, or the run replaces the language's main result:

```
ptl eval --lang uk --spell-out-numbers --out results/eval-numbers/uk.json
```

- The summary says which way was used (`spell_out_numbers`; older files count as
  false). `text_sha256` in the rows is the checksum of the sentence before its
  numbers are replaced.
- The clips go into a folder `numbers-as-words/` inside the stop rule's folder,
  so clips made the other way are never scored by mistake.
- The report and `ptl eval errors` refuse to mix the two ways, and the report
  doesn't compare a full set with a subset that was spoken the other way. The
  scaling study speaks numbers as written, and its curve refuses anything else.
- **Only the speech changes, not the scoring.** Sentence and transcript are
  compared as written, so the error rates can be set beside earlier ones. Writing
  the numbers of both as words would hardly matter: on the saved results it moved
  the CER of the sentences with digits by at most 0.043, for real recordings and
  the fine-tuned model in all eight languages.

A sentence without digits is spoken from the same text either way.

## ASR transcripts and silence hallucinations

Whisper's language is always forced. Both Whisper backends use the standard
temperature fallback `(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)` with
`logprob_threshold=-1.0` and `no_speech_threshold=0.6`, so near-silent outputs
are skipped or retried instead of being hallucinated into roughly twenty
characters. Per-utterance rows in `results/eval/<code>.utts.jsonl` store
`hypothesis_raw` and `hypothesis_norm` so impossible CERs can be audited from
the transcript without the summary carrying transcript text.

### When a transcript counts as a loop

Whisper sometimes repeats one phrase until its token limit. The libraries look
for that with zlib's compression ratio over UTF-8 bytes and try again above 2.4.
A Tamil letter takes three bytes that share a prefix, so correct Tamil compresses
better than correct English: 20 of the 100 Tamil test sentences are over 2.4
themselves, and none in the other seven languages. Correct Tamil transcripts were
thrown away and replaced by a sample drawn at a higher temperature.

`polyglot_tts.eval.asr.is_repetitive` replaces that measure in both libraries,
for every language and every system. A transcript is a loop when either

- it compresses more than 1.8 times with every character counted as one byte, or
- one phrase stands at least 3 times directly after itself, over at least 12
  characters.

Measured on the reference sentences (the other sentences are the prepared
training and validation texts):

| Language | Test sentences: highest compression / repeats | Taken for a loop | Other sentences | Taken for a loop |
| --- | --- | --- | --- | --- |
| pa | 1.44 / 1.86 | 0 of 100 | 1.66 / 2.33 | 0 of 791 |
| ta | 1.62 / 1.86 | 0 of 100 | 2.43 / 1.94 | 1 of 788 |
| bn | 1.40 / 2.17 | 0 of 100 | 1.94 / 2.60 | 1 of 821 |
| ur | 1.64 / 1.80 | 0 of 100 | 1.88 / 2.40 | 1 of 817 |
| fa | 1.45 / 1.69 | 0 of 100 | 1.73 / 1.95 | 0 of 739 |
| uk | 1.57 / 1.86 | 0 of 100 | 1.30 / 1.92 | 0 of 2386 |
| vi | 1.45 / 2.40 | 0 of 100 | 1.61 / 2.40 | 0 of 863 |
| ro | 1.61 / 1.73 | 0 of 100 | 1.63 / 1.88 | 0 of 765 |

The second condition is there for Punjabi and Bengali. Whisper's token limit
allows only about a hundred of their characters, so a loop that begins halfway
is too short for the compression to show it.

The summary records all of this as `asr.retry`: the rule, both limits, the two
thresholds, the temperatures and the seed. It is null in files from before, whose
transcripts were judged per byte.

### Retries give the same transcript every time

Every clip starts from seed 1337. Two properties of the libraries needed work:

- `mlx-whisper` compiles its sampling function, which freezes the random key. The
  same draw was then used for every token and a seed had no effect. The backend
  samples without that compilation.
- CTranslate2, under `faster-whisper`, reads its seed only when a model is
  loaded. The backend loads the model again before the next clip whenever a clip
  needed a retry, so a run that carries on after an interruption gives the same
  transcripts as one that wasn't interrupted.

Each row also has the `seed` and `text_sha256` of the request that made the
clip, so the results show that base and fine-tuned got the same seed and text.
They are noted in `requests.jsonl` beside the clips when a clip is made, not
worked out afterwards. They are null for recordings, for clips from before this
was noted and in older result files.

The summary's `decoder` comes from the same notes: `mlx` or `torch` when that ran
the speech transformer for every clip, `mixed` when both did, and null when it
isn't known for a clip. So it stays right when a later run scores clips that an
earlier one made.

## What the remaining errors consist of

`ptl eval errors` breaks the errors in saved results down by kind of sentence and
clip. It reads `<lang>.json`, `<lang>.utts.jsonl` and the test sentences, and
loads no model and no audio:

```
ptl eval errors --results results/eval --items-dir data/eval/fleurs100 --out results/error-breakdown.md
```

Without `--out` it prints the page, and `--langs uk,ta` picks languages. It works
out every error rate again from the sentence and the transcript, and stops if one
differs from the saved row, so results can't be read against the wrong
sentences. It also refuses to put languages with different stop rules or
recogniser settings on one page.

| Table | What it shows |
| --- | --- |
| Sentences with digits | CER of the sentences that contain a digit and of the others |
| Numbers that arrive | How many of the numbers in the sentences stand in the transcript as the same digits |
| Sentences with words in Latin letters | The same split for Latin words; Romanian and Vietnamese are left out, because they are written in Latin letters |
| Sentence length | CER of the shortest, middle and longest third of each language's sentences |
| Clips cut short or running over | Clips under 60% and over 200% of the real recording's length, and clips cut off: under 60% with a CER above 0.25, as in `docs/evidence/stop-rule.md` |
| Kinds of errors | Wrong, missing and extra characters, and the CER with all spaces left out |

The real recordings are in the tables too, because the recogniser makes mistakes
of its own. Two columns need an explanation:

- **Beyond the recordings** is the difference between the two groups of sentences
  minus the same difference in the real recordings. What is left can't be
  explained by the recogniser finding those sentences harder.
- **Adds to the CER** is the CER of all sentences minus the CER of those outside
  the group: how much lower the error rate would be if the group were as good as
  the rest.

The same page then compares each model with the real recordings of the same
sentences: how many sentences are better or worse, what is left without the five
that favour the model most, how many transcripts lost their end, letters of
another script, spellings the recogniser often swaps, and groups by how fast the
speaker read. `--recordings` also measures how noisy each recording is. It needs
the recordings and has to run in the project folder.

### How sure the numbers are

Each table gives the number of sentences or clips behind its rows. Intervals are
95% and come from 10,000 resamples of the sentences with a fixed seed. All seeds
of a sentence stay together, and all systems share the same draws, so systems are
compared on the same sentences. If none or all of the numbers are found,
resampling would give an interval of no width; the exact binomial bound over the
sentences is used instead.

A group of fewer than 10 sentences gets no rate. A difference whose interval
includes zero is shown as "not clear", with the interval. The counts of clips
have no interval: they describe these clips and nothing more.

### What it can't show

- The groups overlap. A sentence with digits may also be long or cut off, and the
  tables don't separate these causes.
- A number counts as found only if it is written with the same digits. The
  recogniser sometimes writes a correctly spoken number as a word, so only the
  distance to the recordings says something about the speech.
- A clip counts as cut off partly because of its CER, so the share of errors in
  those clips describes them and isn't the gain to expect from a fix.
- There are many comparisons on one page. About one in twenty looks clear by
  chance.

## Why Punjabi scores better than real recordings

With the stop rule of three repeats, the recogniser makes fewer mistakes on the
fine-tuned Punjabi speech (CER 0.293) than on people reading the same sentences
(0.346). In Bengali there is no clear difference (0.287 and 0.276). This doesn't show that the
model speaks better than a person. `ptl eval errors --recordings` gives these
numbers, with 100 sentences for each language and 95% intervals:

| Possible reason | Punjabi | Bengali |
| --- | --- | --- |
| Fine-tuned minus recordings | -0.053 (-0.075 to -0.033) | not clear (-0.018 to +0.038) |
| A few sentences | No: 67 better, 28 worse, and -0.036 without the best five | 41 better, 54 worse |
| Another script | No: no letters of another script in either | 8 letters in the recordings' transcripts, 69 in ours |
| Spelling, with near spellings counted as equal | Not the reason: 0.307 for the recordings, 0.244 for ours | 0.260 and 0.276 |
| Transcripts that lost their end | Not the reason: 21 for the recordings, 24 for ours; -0.065 without them | 19 and 19; not clear without them |
| Recordings with little noise, read slowly | **No lead left**: 0.246 for the recordings, not clear (-0.009 to +0.027), 38 sentences | not clear, 16 sentences |
| Recordings with noise, read fast | **-0.104** (-0.139 to -0.073), 38 sentences | not clear, 16 sentences |

So the lead comes from the recordings. The recogniser's error rate on them rises
from 0.245 in the third with the least noise to 0.424 in the third with the most.
On the model it rises only from 0.238 to 0.314 for the same sentences, so part of
the rise is that those sentences are harder. The noisy Punjabi
recordings are also the ones read fast (rank correlation -0.66 between pace and
loudness range), and 100 sentences can't tell the two apart. The groups were chosen
after the lead was known, so they explain this result and aren't a test of a
prediction. Nobody who speaks Punjabi has listened to the recordings for reading
mistakes.

### Both error rates are too high

`mlx-whisper` stops after 224 tokens. That is enough for every test sentence in the
other six languages, but only for about 100 characters of Punjabi or Bengali. Counted once
with Whisper's own tokenizer, this many of 100 transcripts are at the limit or
over it (from 215 tokens, because the time marks count too):

| Language | Recordings | Base | Fine-tuned |
| --- | --- | --- | --- |
| pa | 45 | 50 | 46 |
| bn | 42 | 31 | 47 |

Some lose nothing or only a few letters, others the last words. The recogniser also
spells both languages loosely: it writes long vowel signs for short ones and drops
the signs for doubled and nasal sounds in Punjabi, for people and models alike.

### What the numbers can and can't support

- They support that fine-tuning helps: 0.930 to 0.293 in Punjabi and 0.913 to 0.287
  in Bengali, on the same sentences with the same recogniser and the same limit.
- They don't support that either model is as clear as a person, or clearer. That
  needs people who speak the language to listen.
- They don't say how many letters a listener would miss, and they can't be compared
  with the CER of other languages.

## Code-switching evaluation (FR-2.4)

### Set format

There are sets for Punjabi, Tamil and Urdu, 40 sentences each. No native speaker
has checked them yet, so every row still says `needs_review` and there are no
results. A set is a JSONL file at `data/eval/codeswitch/<code>.jsonl` with one
sentence per line:

| Field | Meaning |
| --- | --- |
| `utt_id` | Unique utterance id within the language |
| `text` | Sentence text with every English span wrapped in `<en>...</en>` or `<en alt="...">...</en>` (native-script variant) |
| `status` | `reviewed` or `needs_review` |
| `reviewer` | Name or id of the native speaker who checked the row (`null` while pending) |
| `licence` | Always `CC-BY-4.0` |

Example row:

```json
{"utt_id": "cs_pa_0001", "text": "ਮੈਨੂੰ <en>wifi password</en> ਦੱਸੋ।", "status": "reviewed", "reviewer": "native-pa-1", "licence": "CC-BY-4.0"}
```

Markup rules enforced when the set is loaded:

- `<en>` / `<en alt="...">` and `</en>` must be balanced, not nested, and spans and alt values must be non-empty; unknown `<en ...>` attributes are rejected.
- Every row must contain at least one English span.
- `utt_id` values must be unique.
- `licence` must be `CC-BY-4.0`; unknown fields are rejected.

The plain sentence with the tags removed (the English words stay in place) is
sent to the synthesizer. There is no ground-truth audio for code-switched
sentences, so `gt` is never scored; the result covers `base` and `ft`.

### Review gate

`ptl eval --set codeswitch --lang <code>` refuses to run when any row still has
`status: needs_review`. Passing `--allow-unreviewed` evaluates the set anyway
and records the choice in `results/codeswitch/<code>.json` as
`"allow_unreviewed": true` alongside `"n_unreviewed"`; a fully reviewed run
records `false` and `0`.

### Scoring

1. **Normalisation.** The plain reference sentence and the forced-language ASR
   hypothesis both go through `polyglot_tts.text.normalize.normalize_for_eval`
   (NFC, lowercase, punctuation/symbol removal, whitespace collapse, the
   Urdu/Persian yeh/kaf mapping, and Romanian cedilla ş/ţ folded to comma-below
   ș/ț for references, hypotheses and stored manifest text).
2. **Full-sentence CER.** Character edits over the whole normalised sentence,
   pooled across utterances as total edits divided by total reference
   characters.
3. **English-span CER.** Each English span has a primary text and may carry a
   native-script variant (`<en alt="ਅਲਾਰਮ">alarm</en>`), because a forced-language
   Whisper transcription often writes English words in the target script rather
   than Latin letters. Each primary span is normalised on its own and located
   in order inside the normalised full sentence; overlapping or unfindable
   spans are a hard error. The hypothesis is aligned to the reference at the
   character level with a unit-cost Levenshtein dynamic program (substitution,
   insertion and deletion each cost 1). Backtracking prefers a diagonal
   match/substitution on ties, then a reference deletion, then a hypothesis
   insertion, so equal-cost alignments are deterministic. For each candidate
   variant (primary or alternative), the candidate's normalised text is
   substituted for the primary span in the normalised reference, the whole
   hypothesis is re-aligned to that variant reference, and the alignment
   columns from the first to the last column consuming a variant-reference
   character in the substituted span region define the aligned span region.
   Every variant character must appear there, and hypothesis insertions
   strictly inside the region are included while insertions before or after the
   span are not. Re-aligning with the substituted reference is necessary when
   the alternative has a different character length (for example Gurmukhi
   `ਸਤ ਸ੍ਰੀ ਅਕਾਲ` for `hello`), because a slice taken from the Latin-primary
   alignment cannot match the longer/shorter spelling. The variant with the
   fewest aligned-region edits wins (ties keep the primary) and its normalised
   character length is the span reference denominator.
   The matched variant text is recorded per utterance (`matched_variants` in
   the per-utterance rows) and counted per system in `variant_matches` in
   `results/codeswitch/<code>.json`. Span CER is total span edits divided by
   total matched span reference characters across all spans of all utterances,
   reported as `english_cer` with `english_chars` and `spans` counts.

This means a hypothesis that inserts or shifts words *around* a span does not
penalise the span, while any change inside the span words does; scoring the
span against the whole-sentence position or a raw substring match would get
one of those cases wrong.

### Output and report

`ptl eval --set codeswitch --lang <code>` writes
`results/codeswitch/<code>.json` (`CodeSwitchResult`):

- `lang`, `n_utts`, `allow_unreviewed`, `n_unreviewed`
- `asr`, `voice_id`, `adapter`, `base_model`, `git_sha`, `created_at`
- `systems.base` / `systems.ft`, each with `cer`, `english_cer`,
  `english_chars`, `spans`

`ptl report` adds a `## Code-switching` table to `results/REPORT.md` whenever
such files exist (language, utterance count, base and ft full and English-span
CER, review status); `ptl report --check` covers the table because it is part
of the deterministic render.

## Watermark robustness study (FR-2.8)

`ptl watermark-study --langs pa,ur,vi --n 100 [--audio-root artifacts/eval_audio]`
measures how well two watermarks survive common audio transformations. The
study runs on **clean, unwatermarked inputs**: it reads each language's FLEURS
ground-truth clips (`gt_audio_path` from `data/eval/fleurs100/<lang>.jsonl`),
which are real recordings with no watermark. Missing or unreadable gt audio is
a hard error: the study never falls back to `ft` clips, which the synthesizer
already watermarked with Perth, and it does not synthesise replacements.
Using the real gt recordings avoids re-watermarking audio. Every clip is
resampled to 16 kHz mono before watermarking, so both the Perth implicit
watermarker and AudioSeal (0.2.x, 16 kHz checkpoints) see the sample rate they
are defined for.

### Watermarkers and attacks

| Watermarker | Implementation | Notes |
| --- | --- | --- |
| `perth` | `perth.PerthImplicitWatermarker` (CPU) | implicit neural watermark, score from `get_watermark(..., round=False)` clipped to [0, 1] |
| `audioseal` | `audioseal.AudioSeal` generator/detector 0.2.x (`audioseal_wm_16bits`, `audioseal_detector_16bits`, CPU) | score is the detector probability averaged over frames |
| `fake` | deterministic fixed-score watermarker | only for offline unit tests; not for reported results |

Each watermarked clip goes through four attacks:

| Attack | Method |
| --- | --- |
| `none` | no change |
| `mp3_64kbps` | encode to MPEG Layer III at 64 kbps constant bitrate and decode back with the installed `soundfile`/libsndfile MP3 support; the exact encoder version is recorded in `mp3_encoder` |
| `resample_8k` | resample down to 8 kHz and back to 16 kHz |
| `noise_10db_snr` | add Gaussian white noise scaled so the noise power is 10 dB below the signal power, seeded per clip from `sha256("<lang>:<utt_id>")[:8]` |

The attack chain is deterministic. White-noise SNR is measured as
`10 log10(sum(clean^2) / sum(noise^2))`; the test checks that the measured SNR
of the 10 dB noise attack is within 0.1 dB of 10 dB.

### Detection and output

A clip counts as detected when the watermarker's detector score is at least
0.5. For every language × watermarker × attack combination the study records
the number of clips, the detection rate (detected / clips) and the mean score
in `results/watermark.json` (`WatermarkResult`, schema version 1), together
with `langs`, `n_per_language`, `clips`, `mp3_encoder`, `detect_threshold`,
`watermarkers`, `attacks`, `git_sha` and `created_at`. Every cell records
`input_source` (`"gt"` for the clean FLEURS recordings; older files without
the field validate with `"unknown"`).

The study also records **unwatermarked control** cells for every language ×
detector × attack: the same clean clips (no watermark applied) go through each
attack and the same detector, with `"watermark": "none"`, `"control": true` and
`"detector": "<watermarker name>"`. Their detection rate is the false-positive
rate of that detector under that attack; a detector that always returns a high
score shows a 1.0 control rate. Cells for watermarked rows carry `"detector"`
too and `"control": false`; older result files without these optional fields
still validate. In the report table, control rows are labelled `none` when a
single detector is present and `none (<detector>)` when several detectors are
reported.

`ptl report` adds a `## Watermark robustness` section with a
`Language | Watermark | Attack | Clips | Detection rate | Mean score` table
whenever `results/watermark.json` exists; `ptl report --check` covers that
table. The real full study needs weights and all 100 clips per language and is
run separately from the offline test suite.

The unit tests cover the full attack chain with deterministic fake
watermarkers, refusal of missing gt audio instead of falling back to ft clips,
per-cell `input_source`, SNR math, MP3 and resampling round-trip lengths, the
JSON schema and report table, and a small real-Perth CPU run on a 2 s 1000 Hz
sine (watermarked score ≥ 0.5, clean score < 0.5).

## Planted-bug audit of the later evaluation additions

Each bug below was planted temporarily in the working tree, the relevant test
files were run to confirm a named test fails, and the mutation was reverted
before committing. This repeats the first planted-bug audit for the later
evaluation additions (multi-seed evaluation, code-switching, watermark study
and full-set leakage coverage).

| # | Planted bug | Mutation | Test that caught it |
| --- | --- | --- | --- |
| a | `base` and `ft` no longer share the per-utterance seed | in `eval/runner.py::synthesize_systems`, increment `seed` by 1 when `system == "ft"` before building the `SynthRequest` | `tests/eval/test_runner.py::test_base_and_ft_share_text_voice_seed` (fails on differing `seed`: `1916695486 != 1916695487`, both 3-seed and single-seed request pairs checked) |
| b | English spans scored against the whole-sentence alignment instead of their aligned span region | in `eval/codeswitch.py::score_utterance`, use `columns` (the full alignment) as `region_columns` for every span | `tests/eval/test_codeswitch.py::test_score_utterance_scores_span_against_aligned_region` (fails with `span_edits == 7` instead of `0` for a prefix insertion outside the span) |
| c | watermark attack applied after detection instead of before | in `eval/watermark.py::run_watermark_study`, call `watermarker.detect(marked)` before `apply_attack` for every attack | **No existing test caught this**: all 8 watermark tests passed with the bug planted because the fake watermarker returned a constant score regardless of audio. Added `tests/eval/test_watermark.py::test_attack_is_applied_before_detection` (`MarkerWatermarker` only detects the untouched constant mark; with the bug planted the `noise_10db_snr` cell scored a 1.0 detection rate instead of 0.0 and failed; after reverting it passes) |
| d | full FLEURS test-set overlap no longer checked by the leakage gate | in `data/leakage.py::load_sources`, iterate only `EVAL_DIRNAME` and skip `FULL_EVAL_DIRNAME` | `tests/data/test_leakage.py::test_full_eval_sentence_in_train_is_detected` (fails: `leakage-check` prints `LEAKAGE 0` and exits 0 instead of 1) |

The new test in (c) closes the only gap the audit found; all four planted bugs
are now caught by explicitly named tests.

## Dialogue speaker consistency (FR-2.5)

`ptl eval dialogue --manifest <dialogue out>/manifest.json` reads the manifest
written by `ptl dialogue` and checks every voice that has at least two turns:

- **Same-voice turn SIM:** the mean pairwise cosine similarity between the
  16 kHz embeddings/scorer similarities of that voice's turn clips (WavLM
  primary via the configured SIM-WavLM scorer).
- **Anchor self-SIM:** similarity between the voice's anchor clip
  (`artifacts/voices/<voice>/anchor.wav`) and a freshly re-synthesised anchor
  (the same fixed English anchor sentence and seed rendered again by the
  configured synthesizer). If the anchor file does not exist yet, the anchor
  sentence is rendered twice and the two renders are compared.
- **Check:** the voice passes when `same_voice_sim ≥ 0.8 × anchor_self_sim`;
  `ratio = same_voice_sim / anchor_self_sim` (0 when the anchor self-SIM is
  not positive).

The command writes `results/dialogue.json` (`DialogueResult`, schema version 1)
with one `VoiceConsistency` entry per checked voice, and prints
`DIALOGUE OK ratio=<min ratio>` when every voice passes or
`DIALOGUE FAIL ratio=<min ratio> voice=<failing voices>` and exits 1
otherwise. `ptl report` renders a `## Dialogue` table (voice, turns,
same-voice SIM, anchor self-SIM, ratio, pass/fail) when the file exists, and
`ptl report --check` covers it. Unit tests inject stubbed duration embeddings
to cover pass and fail cases without loading real speaker weights.


## Multi-seed evaluation notes

With `ptl eval --seeds K`, the per-utterance seed for seed index `k` is the
original single-seed value for `k = 0` and `sha256(f"{utt_id}:{k}")[:8] % 2**31`
for `k > 0`; base and ft share text, voice and seed for each `k`. Clips are
kept per seed (`<utt_id>.wav` for seed 0, `<utt_id>.seed<k>.wav` for seed `k`),
under `artifacts/eval_audio/`, in `repetition-<rule>/` for every stop rule but 2,
and for fine-tuned clips in a folder named after the adapter's checksum.
The ASR fixture lookup key follows the same rule:
`{system}/{utt_id}` for `k = 0` and `{system}/{utt_id}.seed{k}` for `k > 0`, so
recorded backends can supply a different transcript per seed.

The reported CER/WER confidence interval resamples **utterances as clusters**:
all seed rows of one `utt_id` are drawn together (keeping every seed of the
drawn utterance), so correlated seeds are not treated as independent
observations. When seeds produce identical transcripts the clustered interval
therefore equals the single-seed interval. `BootstrapResult.n_utts` counts
utterances (clusters) while `n_rows` reports the pooled rows separately (for
example 4 utterances with 2 seeds give `n_utts=4`, `n_rows=8`). The written
`EvalSummary` also records `n_utts` (utterances/clusters) and `n_rows` (scored
rows, including every system and seed) side by side; older result files without
`n_rows` still validate. `gt` is the same real recording for every seed and is
scored once, so it carries no `*_seed_*` fields.

When seed fields are present, the report cells show the mean ± standard
deviation across seeds and the CER change column, per-language average, README
block and quality gate all use that same per-seed mean (falling back to the
pooled CER for single-seed summaries), so no derived number mixes both.

`results/eval_seeds/<lang>.json` holds the seed check that was made on a cloud
GPU. The report shows it in a table of its own, because the main table uses
another recogniser, and refuses it when its languages were scored with different
recognisers or stop rules.

### Comparing the full test set with the 100 sentences

The report says whether the error rate on the 100 sentences lies inside the
interval of the full set. It only does so for two scorings of the same adapter
with the same recogniser, stop rule and voice. The full sets are scored with
`faster-whisper-cuda`, so the main result (`mlx`) usually doesn't qualify; the
published model's file in the scaling study (`results/scaling/<lang>-3h.json`)
does. Without a match the table says what differs.

### Carrying on after an interruption

While a language is being scored, every clip's transcript and scores are added
to `<out>.partial.jsonl`. A later run takes them over when the clip, the
recogniser with its settings, the other scorers and the voice's anchor clip are
unchanged; a clip whose scoring failed is scored again. The file is removed when
the results are written, and the summary is written last and in one step.

### What is checked before speech is made

`ptl eval` first checks what can be wrong without a model: the options, every line
of the sentences, that each real recording opens (when `gt` is scored), the
recorded transcripts, the adapter's `meta.json`, and that the result can be
written to `--out`. A fault ends the run with one line that names the file or
option. `ptl eval report` names a result file it can't read.

### Scoring failures, stale references and report details

An ASR exception is caught per utterance like a scorer failure: the row keeps an
empty hypothesis, stores `asr: <ExceptionType>: <message>` in `scorer_error`,
counts toward the failed-utterance threshold and scoring continues. At scoring
time each item's stored `text_norm` is checked against
`normalize_for_eval(item.text, lang)` and a mismatch raises an error naming the
utterance rather than scoring against stale normalisation.

When per-utterance `.utts.jsonl` rows exist, `results/REPORT.md` includes a
short-output count table per language and system (`gt`, `base`, `ft`). Report
rendering resolves `configs/eval.yaml` next to the results directory (the
results directory's parent) rather than from the current working directory, so
`--check` is independent of where it is invoked.
