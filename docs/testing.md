# Testing

## Which tests run where

| Tests | Command | Where |
|---|---|---|
| Unit tests and the end-to-end checks in `tests/e2e/` | `uv run pytest -m "not model and not slow" -q` | every pull request |
| Space tests | `uv run pytest space/tests -q` | every pull request |
| Pipecat and LiveKit plugins | the commands in `.github/workflows/ci.yml` | every pull request |
| Real weights | `uv run pytest -m model -q` | by hand, on a Mac with the weights cached |

Nothing that runs on a pull request uses the network, a key or real weights.

## The published numbers are calculated twice

`tests/e2e/rescore.py` calculates the evaluation again from the transcripts in
`results/eval/*.utts.jsonl`. It is written from the definitions in
[eval-rigour.md](eval-rigour.md) and imports nothing from `polyglot_tts`: it has
its own text cleaning, edit distance and resampling. A pull request fails if a
committed result disagrees with it.

It checks that:

- every test sentence is scored exactly once per system and seed, and base and
  fine-tuned are scored on the same sentences and seeds;
- each transcript is cleaned as documented, and each sentence's character and
  word error rate is right;
- the error rates, their 95 % intervals and the speaker and naturalness
  averages in each summary follow from the sentences;
- the interval is close to one from other random numbers;
- the tables, averages and flags in `results/REPORT.md` and the quality gate
  follow from the summaries;
- all languages in the table used the same recogniser, base model, voice, seed
  rule and stop rule.

The reference sentences are in `tests/e2e/fleurs_references.jsonl` (FLEURS,
CC-BY-4.0). The full test sets aren't covered, because their text isn't in the
repository.

What it can't check from the saved rows:

- **Seed and text sent to the model.** The rows hold the seed's index, not the
  seed or the text. `tests/eval/test_runner.py` covers that base and fine-tuned
  get identical requests.
- **The scores of single clips.** Speaker similarity and UTMOS need the audio and
  the scoring models; only their averages are recalculated.

### Reading the numbers

- The average change is the change of the mean error rate, not the mean of the
  eight changes. With the first committed results that is −67.2 %; the mean of
  the changes is −64.0 %.
- Clips shorter than one second are padded with silence before speaker scoring
  and stay in the averages. The base model makes more of them in seven of the
  eight languages, Romanian being the exception.

## Test sentences in the training data

`ptl data leakage-check` looks for exact matches after text cleaning.
`tests/e2e/overlap.py` also finds sentences that are nearly the same, by edit
distance. It needs the training data, so it runs by hand:

```bash
uv run python -m tests.e2e.overlap data/processed
```

Result on 24 December 2026, for the data the eight adapters were trained on:

| Language | Training clips | Validation clips | Exact | 90 % or more | Closest pair |
|---|---|---|---|---|---|
| pa | 1064 | 30 | 0 | 0 | 39 % |
| ta | 1000 | 33 | 0 | 0 | 43 % |
| bn | 1010 | 45 | 0 | 0 | 37 % |
| ur | 1053 | 33 | 0 | 0 | 43 % |
| fa | 963 | 41 | 0 | 0 | 42 % |
| uk | 2374 | 48 | 0 | 0 | 36 % |
| vi | 1086 | 53 | 0 | 0 | 46 % |
| ro | 969 | 45 | 0 | 0 | 42 % |

No test sentence is contained in a longer training sentence either, so nothing
has to be taken off the error rates for this. Run it again for any new or larger
training set.
