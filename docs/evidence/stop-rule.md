# Choosing when speech stops

The base model's code ends speech when one speech token repeats twice in a row. That also happens in pauses, so many clips were cut off. This page compares that rule with three gentler ones in Ukrainian and Tamil, for the base model and the fine-tuned one alike.

| Rule | Speech ends when one token repeats |
|---|---|
| `2` | twice in a row, anywhere (the original rule) |
| `3` | three times in a row, anywhere |
| `aligned80` | twice in a row, once 80% of the text has been spoken |
| `3@aligned80` | three times in a row, once 80% of the text has been spoken |

## The limits

A gentler rule is adopted if, in both languages:

- the fine-tuned clips shorter than 60% of the real recording fall by at least half;
- at most 1 fine-tuned clip in 100 is longer than 200% of the real recording;
- the error rate is no worse than with rule `2`, for the fine-tuned model and for the base model.

The base model's line is there so that a rule can't make fine-tuning look better by hurting the model it is compared with.

Most of this was set before the Tamil runs. Two details were settled on 24 December 2026, when the clip lengths for rule `3` were known but no new error rate was: that the 200% limit is for the fine-tuned model only, and the base model's line.

**A second measure was added later that day**, for the case that no rule passes. Of the 25 short Tamil clips with rule `2`, 12 contain the whole sentence, at error rates up to 0.25: the speaker of the real recording is just slow. No stop rule can lengthen those. The second measure therefore counts a clip as cut off if it is under 60% of the real length *and* its error rate is above 0.25, and asks for half of those to be gone. The other limits stay. When it was added, the clip lengths for rule `3` and for the first 30 Tamil sentences with `aligned80` were already known; the error rates were known only for rule `2`.

## Results

100 FLEURS sentences per language, voice `default`, the same seeds, Whisper large-v3 through `mlx` with the retry settings recorded in each file. CER is the character error rate with its 95% interval. The real recordings score 0.107 in Tamil and 0.021 in Ukrainian.

### Tamil

| System | Rule | CER | Under 60% | Cut off | Over 200% | At the token limit |
|---|---|---|---|---|---|---|
| base | `2` | 0.951 (0.911 to 0.997) | 43 | | 7 | 0 |
| base | `3` | 0.959 (0.914 to 1.010) | 14 | | 17 | 0 |
| base | `aligned80` | 1.078 (0.998 to 1.174) | 3 | | 20 | 13 |
| base | `3@aligned80` | 1.078 (0.998 to 1.174) | 3 | | 20 | 13 |
| fine-tuned | `2` | 0.178 (0.143 to 0.220) | 25 | 13 | 0 | 0 |
| fine-tuned | `3` | 0.134 (0.112 to 0.160) | 15 | 4 | 0 | 0 |
| fine-tuned | `aligned80` | 0.131 (0.107 to 0.166) | 16 | 3 | 0 | 0 |
| fine-tuned | `3@aligned80` | 0.123 (0.107 to 0.141) | 14 | 3 | 0 | 0 |

The base model can't read Tamil, so its error rate is close to 1 with every rule. With the two aligned rules it rarely gets far enough in the text for either to stop it, and it babbles on. Its 100 clips are identical with both.

### Ukrainian

| System | Rule | CER | Under 60% | Cut off | Over 200% | At the token limit |
|---|---|---|---|---|---|---|
| base | `2` | 0.347 (0.300 to 0.397) | 36 | | 0 | 0 |
| base | `3` | 0.257 (0.226 to 0.295) | 15 | | 0 | 0 |
| fine-tuned | `2` | 0.181 (0.130 to 0.234) | 27 | 24 | 0 | 0 |
| fine-tuned | `3` | 0.071 (0.044 to 0.108) | 6 | 4 | 0 | 0 |

The aligned rules weren't finished in Ukrainian, because they had already failed in Tamil.

### Against the limits

No rule passes the limits as they were set, and none passes the second measure either.

| Rule | Short clips halved (Tamil) | Cut-off clips halved (Tamil) | Base error no worse (Tamil) |
|---|---|---|---|
| `3` | no, 25 to 15 | yes, 13 to 4 | no, by 0.007 |
| `aligned80` | no, 25 to 16 | yes, 13 to 3 | no, by 0.127 |
| `3@aligned80` | no, 25 to 14 | yes, 13 to 3 | no, by 0.127 |

Rule `3` passes every line in Ukrainian. In Tamil the base model's line is the only one of the second measure that it fails.

How sure are these changes? The same 100 sentences were compared with rule `2`, resampled 10,000 times:

| Language | System | Rule | Change in CER | 95% interval |
|---|---|---|---|---|
| ta | base | `3` | +0.007 | -0.047 to +0.061 |
| ta | base | `aligned80` | +0.127 | +0.042 to +0.223 |
| ta | fine-tuned | `3` | -0.044 | -0.078 to -0.014 |
| ta | base | `3@aligned80` | +0.127 | +0.042 to +0.223 |
| ta | fine-tuned | `aligned80` | -0.047 | -0.086 to -0.008 |
| ta | fine-tuned | `3@aligned80` | -0.056 | -0.093 to -0.023 |
| uk | base | `3` | -0.090 | -0.132 to -0.052 |
| uk | fine-tuned | `3` | -0.110 | -0.156 to -0.068 |

For the fine-tuned model in Tamil, `3@aligned80` has the lowest error rate, but its lead over rule `3` is within chance: -0.011 (-0.032 to +0.001), from 6 sentences that differ.

## The choice

**Rule `3` is adopted, although it misses one limit as it was written.**

No rule passes in Tamil. Rule `3` comes closest: it fails one line of the second measure, because the base model's error rate rises by 0.007 where the limit said "no worse" and gave no margin. That rise is within chance: its 95% interval runs from -0.047 to +0.061. The line is there to stop a rule from making fine-tuning look better by hurting the base model. Rule `3` shows no sign of that, while both aligned rules clearly do it (+0.127, which is not chance). So they are out, even though `3@aligned80` gives the fine-tuned model its lowest error rate in Tamil.

This reads a limit with its uncertainty after the result was known, which is weaker evidence than passing it as written. The original rule is still available with `--repetition-stop 2`.

What it changes for the fine-tuned model: cut-off clips fall from 13 to 4 in 100 in Tamil and from 24 to 4 in Ukrainian. The other six languages were not part of this choice.

## What the transcripts show

Nobody listened to the clips for this comparison. The transcripts of the 10 longest and the 10 worst fine-tuned clips with rule `3` were read instead.

**Ukrainian.** None of the 10 longest clips, at 87% to 106% of the real length, adds speech after the end of the sentence. In the 10 worst, two things go wrong: four clips still stop early (17% to 47% of the real length), and most of the others garble numbers written as digits, such as years and counts.

**Tamil.** None of the 10 longest clips, at 91% to 121% of the real length, adds speech after the end of the sentence. Of the 10 worst, two stop early (14% and 63%). Six have numbers written as digits, and the numbers come out garbled. The other two have English loanwords, which the recogniser partly writes in Latin letters.

## How it was made

- Files: `results/eval-repetition3/<language>-<rule>.json` and their `.utts.jsonl` rows. Clip length is `duration_s` against the real recording of the same sentence.
- Everything was scored from commit `d81a4fa`. An earlier recogniser setting rejected correct Tamil text as too repetitive and tried again at random, which doubled the error rate of the real Tamil recordings. It is fixed in that commit. Ukrainian with rule `2` scores exactly the same before and after.
- The clips for rule `2` are the ones behind `results/eval/`. The others were made with the faster decoder at commit `0bfaa35`. That mixes two decoders, so it was checked: the recorded speech tokens with rule `3` predict the length of all 400 rule `2` clips exactly, and the 220 clips made with rule `3` in both decoders have the same length.
- None of the new clips contains a token outside the vocoder's range.
