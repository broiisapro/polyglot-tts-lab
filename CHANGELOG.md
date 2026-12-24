# Changelog

What changed for someone using the project.

## 1.0.0 (not released yet)

The first release.

**You can**

- Make speech in Punjabi, Tamil, Bengali, Urdu, Persian, Ukrainian, Vietnamese and Romanian, using a small adapter per language on top of Chatterbox-Multilingual V3.
- Run a server that streams speech over WebSocket or returns it over HTTP, and time it under load.
- Compare the base and fine-tuned speech yourself: the same sentences, voice and seeds, with every score in `results/`.
- Retrain a language from public data on an Apple-silicon laptop.

**Know before you use it**

- Numbers written as digits often come out garbled unless you turn on `spell_out_numbers`.
- First sound takes longer than the 0.8 s target, and long sentences can pause while playing.
- There is one voice.
- No native speaker has checked the speech.
- Speech can stop before the sentence ends.

The full list of limits, how to install and how to undo it: [docs/release-v1.0.0.md](docs/release-v1.0.0.md).
