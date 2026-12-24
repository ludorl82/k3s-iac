# voix: Bob's voice and ears, made in the house

Two services: the voice (below) and the [transcription](#transcription).

Qwen3-TTS 0.6B on vega's card, for Home Assistant, over the
[Wyoming protocol](https://github.com/OHF-Voice/wyoming). Chosen by ear by Ludo
on 2026-12-23 among three engines measured by the bench (`banc-modeles/`).

Home Assistant sends the answer while the model writes it. Each finished
sentence is spoken at once, by pieces of about 0.6 s.

Measured on vega (RTX 3050) on 2026-12-24, a text arriving at 33 words a second:

| Text | First sound, from the first word sent | Speech | Done in |
|---|---|---|---|
| 1 short sentence | 0.70 s | 1.4 s | 1.4 s |
| 2 sentences | 0.80 s | 7.1 s | 5.9 s |
| 3 sentences | 0.90 s | 11.0 s | 9.1 s |

About 1.2 times real time, so little room: a card slowed by a fifth would
leave gaps in a long answer. Measured at night, with Frigate detecting
nothing; not yet by day. On stella's RTX 3060 Laptop, where the service first
ran, the same texts gave a first sound in 0.5 to 0.7 s at 1.9 times real time.

About 3.5 GB on the card (5.0 GB with Frigate and bge-m3), 2.8 GB of memory. One voice at a time:
a second caller waits for the end of the sentence being said.

- `serveur.py`: the server. Its log has times, never the text.
- `preparer.py`: the model and the default voice, at pinned revisions, into
  `/var/lib/voix` on vega.
- `requirements.txt`: every library added to the PyTorch image. Moved by hand
  with the image, after a try on a card (Renovate leaves this image alone here).
- `test_serveur.py`: `python3 -m unittest` in this folder.

## Voices

A folder in `/var/lib/voix/voix/<name>/` on vega: `reference.wav`, a clean clip
of a few seconds, and `reference.txt`, exactly what is said in it. No restart;
reload the Wyoming entry in Home Assistant to see the new name.

`fr-ca-male` is the Québec French voice Trelis ships with its model (Apache 2.0).
Imitating someone's voice is that person's decision, and such a clip never goes
into git.

## Home Assistant

Settings, Devices and services, Wyoming: host `vega.tptpt.in`, port `10200`.
Then the voice of an Assist pipeline. **A pipeline has one voice engine and no
second choice**: with vega off, the answer is written but not heard. The way
back is to select Google Cloud again in the pipeline.

## Transcription

Cohere Transcribe 2 (2B parameters, Apache 2.0, not gated) on stella's card,
for Home Assistant, over Wyoming. Picked from the speech bench
(`banc-modeles/`): the fewest word errors on Quebec French.

Measured on stella (RTX 3060 Laptop) on 2026-12-24, through this server, from
the end of the sound to the transcript:

| What | Result |
|---|---|
| 400 Common Voice clips, Quebec or Canadian accent | 5.0 % word errors (the bench's figure), median 0.40 s, p90 0.53 s |
| 12 household commands, **synthetic voice**, clean and with noise | 2.9 % (« Ouvre » heard « Ouvrez » once, « Mets » « Mais » once with noise), 0.13 to 0.43 s |
| Silence, white and brown noise, hum, tone, clicks | empty transcript, under 0.06 s |
| Card at rest | 4 557 MiB; 4 971 MiB kept after a 60 s sound (6 144 on the card) |

The household's own recordings do not exist yet (backlog, « Bancs de la voix »).

- `stt_serveur.py`: the server. Its log has durations, never the text.
- `stt_preparer.py`: the model at a pinned revision into `/var/lib/stt` on
  stella, from the NAS copy (`/modeles/voix`), from Hugging Face without it.
- `stt_requirements.txt`: every library added to the PyTorch image.
- `test_stt_serveur.py`.

**Silence filter.** Silero stands before the model: under 0.1 s of speech the
answer is empty and Home Assistant says it heard nothing, without calling the
agent. It does not catch speech cut too short: the first half second of a
sentence gave the start of it, or an invented few words (« Merci. », « Cette
étoile d'or. »).

**Home Assistant.** Settings, Devices and services, Wyoming: host
`stella.tptpt.in`, port `10300`. Then the speech-to-text of an Assist pipeline.
A pipeline has one engine and no second choice: with stella off, nothing is
heard. The way back is to select Google Cloud (`fr-CA`) again.
