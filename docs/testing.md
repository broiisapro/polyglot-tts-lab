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

## Badly behaved clients

`tests/e2e/test_server_attacks.py` attacks a real server on a real socket:
clients that vanish, cancel at every stage, flood the queue, send nonsense or
stop reading, and a server that is stopped under load. Two things have to hold
throughout: nobody hears speech that isn't theirs, and nothing is spoken for a
client that has left.

Most cases use the fake engine. The language cases use the project's own
tokenizer, adapter switching, decoder and batching on a tiny random model
(`tests/e2e/tiny_server.py`). Its vocoder writes each speech token into the
samples, so one wrong token changes the bytes. Real weights aren't used.

## Commands with wrong input

`tests/e2e/test_bad_input.py` runs the `ptl` commands with the mistakes people
make: a missing file, a folder instead of a file, a wrong language code, a broken
or empty file, a place without write permission, a port in use, an unknown
adapter. Each has to stop with a non-zero exit code and a message that names the
mistake, without a traceback, without loading the speech model and without
leaving a file behind. The tests run the real commands in a folder like the
repository's; looking up another computer or loading weights fails the test.

On 24 December 2026 about 370 cases were tried. The 133 in the file behave
as described. These don't yet, and get a test when they are fixed:

- **A check that checked nothing.** `ptl data leakage-check` prints `LEAKAGE 0`
  when there is no data to compare, and `ptl data build` only warns when the file
  named with `--eval-jsonl` doesn't exist. Read the paths twice.
- **Noticed too late.** `ptl eval` and `ptl bench` only find out that `--out`
  can't be written when the work is done, and `ptl train`, `ptl serve` and
  `ptl dialogue` check some of their input after loading the model.
- **Tracebacks** for broken YAML and for typos in a training or language config,
  and for `ptl data` without an internet connection.

## Do the tests notice a broken line?

A test that can't fail says nothing. On 24 December 2026, 25 important lines were
broken one at a time in a scratch copy, and the tests were run each time.

| Part | Broken | Noticed | Not noticed |
|---|---|---|---|
| Training | 5 | 4 | the learning rate of the new letters |
| Generation | 5 | 3 | adapter dropout left on; base text not decomposed |
| Evaluation | 5 | 4 | a 90 % interval called 95 % |
| Serving | 5 | 2 | a cancel meant for another request; loud samples wrapping round; queue time missing from the engine's own time to first audio |
| Publishing | 5 | 4 | hidden files in the upload |

The code itself was right in all eight cases; only a test was missing. The one
for cancelling is in `tests/e2e/test_server_attacks.py`.

The base-text line matters most for the results. The base model expects accented
letters split into letter and accent. Without that, 12.6 % of the symbols it is
given for the Vietnamese test sentences and 2.3 % for Romanian are unknown to it
(0 % with it), so fine-tuning could look better than it is.

To repeat this, change a line in a copy of the repository, never in a branch, and
run the tests for that part. Check as well that a test that fails passes again on
the unchanged code, and that the change can have an effect: one of the first 25
couldn't, and was replaced.
