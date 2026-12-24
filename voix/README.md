# voix: Bob's voice, made in the house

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
- `relais.py`, `relais.yaml`, `requirements-relais.txt`: the relay, below.
- `test_serveur.py`, `test_relais.py`: `python3 -m unittest` in this folder.

## Voices

A folder in `/var/lib/voix/voix/<name>/` on vega: `reference.wav`, a clean clip
of a few seconds, and `reference.txt`, exactly what is said in it. No restart;
reload the Wyoming entry in Home Assistant to see the new name.

`fr-ca-male` is the Québec French voice Trelis ships with its model (Apache 2.0).
Imitating someone's voice is that person's decision, and such a clip never goes
into git.

## The relay

A pipeline of Home Assistant has one voice engine and no second choice, so
Home Assistant dials `relais` (`relais.py`, on worker2, no card), which asks
the voice on vega and, when it does not speak, Google Cloud
(`fr-CA-Chirp3-HD-Zubenelgenubi`).

- **What counts as not speaking**: refused or no connection in 1 s, an error,
  or 2.5 s without sound. Google then says that sentence from its beginning,
  so a sentence cut in the middle is partly heard twice.
- **The rest of the answer stays with Google**: one change of voice, not one
  per sentence. After a failure the house is left alone for a minute. It is
  asked every 10 s whether it is there, so a machine that is off costs nothing
  to the next questions, and the way back is automatic.
- **Two answers at once**: the second waits for the card, as before. That wait
  is not a failure.
- **What leaves the house**: the text of the sentences Google says, and one
  word every 6 hours, to know that the key still works.
- **Not covered**: worker2 off, or vega and the Internet both down.

The key is a secret made by hand (`relais.yaml`); without it the relay only
passes the house's voice along. `http://relais.voix.svc.cluster.local/` gives
200 when both voices are there, 503 otherwise, for a Kuma monitor.

`test_relais.py` plays the failures on fake engines, and Google's own library
against a local server.

## Home Assistant

Settings, Devices and services, Wyoming: host `worker2.tptpt.in`, port `10200`
(the relay). `vega.tptpt.in`, same port, is the voice alone, without relief:
the way back if the relay is the one in trouble. Then the voice of an Assist
pipeline.
