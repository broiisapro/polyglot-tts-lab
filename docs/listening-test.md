# Listening test

We want to know how natural the computer voices sound to people who speak the
language. This page is in two parts: [for listeners](#for-listeners) and
[for the organiser](#for-the-organiser).

## For listeners

It takes about 15 minutes. You need:

- to have grown up speaking the language (Punjabi, Tamil or Urdu);
- headphones or earphones, and a quiet room;
- a computer or phone with an up-to-date Chrome, Safari, Firefox or Edge.

### 1. Open your link

The person who asked you sends a link for your language. Open it in your normal
web browser. If it opened inside another app (a chat or social app), use that
app's "Open in browser" first, or saving your answers may not work.

### 2. Fill in the three boxes

- **Rater id.** One is already filled in. Keep it, or type a nickname. You
  don't need to use your real name. If someone else has used this page in the
  same browser, type a different one.
- **Are you a native speaker of this language?** Answer honestly. "No" is fine;
  your scores just aren't counted.
- **Are you listening on headphones?**

Then press **Start rating**.

### 3. Rate the clips

There are 60 short clips: 20 sentences, each spoken three different ways, all
mixed up. The sentence is written above each clip.

For each one, press play, listen to the end, and pick a number from **1**
(very unnatural) to **5** (completely natural). Use 2, 3 and 4 for anything in
between.

Judge how natural the speech sounds, not whether you like the voice or agree
with the sentence. There are no right answers. You can replay a clip and change
a score.

The count at the top shows how far you are. **Next unscored clip** takes you to
one you haven't done.

You can stop and come back later: open the same link in the same browser, keep
the same rater id, and press **Start rating**. Your scores are still there.
(Private or incognito windows forget them.)

### 4. Send your file

When all 60 have a score, **Download my ratings** at the bottom lights up. Press
it. A small file called `ratings_` followed by your rater id and `.json` is
saved in your Downloads folder (on a phone, look in the Files app).

**Send that file to the person who gave you the link**, any way you like: email
or chat attachment. The page does not send it for you.

### What is and isn't kept

- The page sends nothing anywhere. No account, no cookies, no tracking.
- Your scores are stored only in your own browser until you download them.
- The file holds the rater id, your two yes/no answers, the language, and a
  score for each clip. It holds no name, email address, age, location or
  recording of you.
- Published results are averages over all listeners. No rater id is published.

Taking part is voluntary, and you can stop at any point.

Please don't look at the project's code or files while you take part. You are
meant to judge the clips without knowing which version is which.

## For the organiser

### Before asking anyone

The three pages are built with `ptl mos kit --langs pa,ta,ur --items 20` and go
live with the site:

- <https://broiisapro.github.io/polyglot-tts-lab/mos/pa-20/index.html>
- <https://broiisapro.github.io/polyglot-tts-lab/mos/ta-20/index.html>
- <https://broiisapro.github.io/polyglot-tts-lab/mos/ur-20/index.html>

Open each one and play a clip before sending it. A "page not found" means the
kits haven't been published yet.

Each kit also has a key, `mos/kits/<kit>/key.json`, saying which clip is which.
It is never committed or shown to listeners. Keep a copy somewhere safe:
without it the ratings can't be counted.

Ask at least three native speakers per language.

### Collecting the files

Put the files for one language in one folder, which git ignores:

```
mos/ratings/pa-20/ratings_r-7kq2mx.json
mos/ratings/pa-20/ratings_r-p3d9ha.json
```

Keep one file per person. If someone sends a second one, delete the first: two
files with the same rater id stop the count. Don't commit these files.

### Counting

```bash
uv run ptl mos aggregate --kit pa-20 --ratings mos/ratings/pa-20
```

This needs `mos/kits/pa-20/` with its `kit.json` and `key.json`, and writes
`results/mos/pa.json`: for each of the real recording, the base model and the
fine-tuned model, the mean opinion score with a 95 % confidence interval over
listeners. The report shows it once the file exists.

### Who is left out, and why

A listener's whole file is left out if:

- they said they are not a native speaker, since naturalness is what a native
  ear judges; or
- their average score for the real recordings is below 3. Someone who finds
  real people unnatural was probably not listening, or misread the scale.

The result says how many were left out. The headphones answer is recorded but
leaves nobody out.
