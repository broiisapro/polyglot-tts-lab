# Choosing when speech stops

The base model's code ends speech when one speech token repeats twice in a row. That also happens in pauses, so many clips were cut off. This page compares that rule with a limit of three repeats, for the base model and the fine-tuned one alike.

A gentler rule is adopted if, in Ukrainian and in Tamil:

- at least half of the clips shorter than 60% of the real recording are gone;
- at most 1 clip in 100 is longer than 200% of the real recording;
- the fine-tuned error rate is not worse.

## Results

100 FLEURS sentences per language, voice `default`, the same seeds, Whisper large-v3 through `mlx`. CER is the character error rate with its 95% interval. A clip hits the token limit at 1000 speech tokens, which is 40 seconds.

| Language | System | Repeats | CER | Under 60% | Over 200% | At the token limit |
|---|---|---|---|---|---|---|
| uk | base | 2 | 0.347 (0.300 to 0.397) | 36 | 0 | 0 |
| uk | base | 3 | 0.258 (0.227 to 0.295) | 15 | 0 | 0 |
| uk | fine-tuned | 2 | 0.181 (0.130 to 0.234) | 27 | 0 | 0 |
| uk | fine-tuned | 3 | 0.071 (0.044 to 0.107) | 6 | 0 | 0 |

Files: `results/eval-repetition3/uk-rule2.json`, `results/eval-repetition3/uk-rule3.json` and their `.utts.jsonl` rows. Clip length is `duration_s` against the real recording of the same sentence.

## What the transcripts show

Nobody listened to the clips for this comparison. The transcripts of the 10 longest and the 10 worst fine-tuned clips with three repeats were read instead.

**Ukrainian.** None of the 10 longest clips, at 87% to 106% of the real length, adds speech after the end of the sentence. In the 10 worst, two things go wrong: four clips still stop early (17% to 47% of the real length), and most of the others garble numbers written as digits, such as years and counts.
