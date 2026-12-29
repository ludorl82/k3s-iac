# voix: Bob's voice and ears, made in the house

Two services: the voice (below) and the [transcription](#transcription).

**Where they run.** On the RTX 3060 12 GB of the arcades (`arcade1`,
`arcade2`: luna's gaming guests, k3s nodes that stay on), one service a card:
together they take 7.9 GB, a card has 12. An arcade someone plays on is in
**game mode** (taint `jeu=actif:NoExecute`, nixos-iac `hosts/luna`,
`arcade-ctl`) and evicts its pods:

| Who plays | The transcription | The voice |
|---|---|---|
| nobody | one arcade | the other arcade |
| one arcade | the other arcade (it outranks the voice there) | nowhere: the relay asks Google |
| both | nowhere: the relay asks Google | nowhere: the relay asks Google |

A move takes about two minutes, during which [the relay](#the-relay) asks
Google. A pod without a card stays Pending and starts by itself when a game
ends. Neither service runs on another host's card (Ludo, 2026-12-27: the relay
and Google are the relief). The figures below were measured where each service ran then
(vega's RTX 3050 for the voice, stella's RTX 3060 Laptop for the
transcription); the paths under `/var/lib` are on whichever node runs the pod.

Qwen3-TTS 0.6B, for Home Assistant, over the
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
  `/var/lib/voix` on the node.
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

A pipeline of Home Assistant has one engine to speak and one to listen, and no
second choice. So Home Assistant dials `relais` (`relais.py`, on worker2, no
card), which asks the voice and the ears wherever they run (their Services) and,
when they do not answer, Google Cloud.

| | The house is out when | Then Google |
|---|---|---|
| Voice, port 10200 | refused, no connection in 1 s, an error, 2.5 s without sound | says that sentence from its beginning, then the rest of the answer (`fr-CA-Chirp3-HD-Zubenelgenubi`): a sentence cut in the middle is partly heard twice |
| Ears, port 10300 | refused, no connection in 1 s, an error, no transcript in 3 s plus a tenth of the sound's length | hears the same sound, kept in memory (`latest_short`, Home Assistant's own default): nobody repeats |

- **An empty transcript is an answer**: the house found no speech. Google is not
  asked, or every noise of the room would go there.
- **The way back is automatic**: each engine is asked every 10 s whether it is
  there, so a machine that is off costs nothing to the next requests. After a
  failed request it is left alone for a minute.
- **Two requests at once**: the second waits for the card, as before. That wait
  is not a failure.
- **What leaves the house**: the sentences Google says and the sounds it hears,
  one word every 6 hours and half a second of silence a day, to know that the
  key still works.
- **Not covered**: worker2 off, or a card and the Internet both down. A wrong
  transcript is not a failure either.

The key is a secret made by hand (`relais.yaml`); without it the relay only
passes the house's engines along. `http://relais.voix.svc.cluster.local/` gives
200 when all of them are there, 503 otherwise, for a Kuma monitor.

`test_relais.py` plays the failures on fake engines, and Google's own libraries
against a local server.

## Home Assistant

Settings, Devices and services, Wyoming: host `worker2.tptpt.in`, port `10200`
(the relay). The node the voice runs on (`kubectl -n voix get pod -o wide`),
same port, is the voice alone, without relief: the way back if the relay is
the one in trouble. Then the voice of an
Assist pipeline.

By address, not by name, for the way back: `stella.tptpt.in` also has an
IPv6 address, where these ports do not answer,
and Home Assistant waits on it until the entry times out (measured from
automatron on 2026-12-24: 6 s without an answer). `worker2.tptpt.in` has one
too, but it refuses at once and Home Assistant goes on to IPv4.

An entry is moved without a restart: its menu, Reconfigure. With an entry
that still dials a node, a card that is off or in game mode is not relieved: Bob
listens without end.

## Transcription

Cohere Transcribe 2 (2B parameters, Apache 2.0, not gated), for Home Assistant, over Wyoming. Picked from the speech bench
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
  the node, from the NAS copy (`/modeles/voix`), from Hugging Face without it.
- `stt_requirements.txt`: every library added to the PyTorch image.
- `test_stt_serveur.py`.

**Silence filter.** Silero stands before the model: under 0.1 s of speech the
answer is empty and Home Assistant says it heard nothing, without calling the
agent. It does not catch speech cut too short: the first half second of a
sentence gave the start of it, or an invented few words (« Merci. », « Cette
étoile d'or. »).

**Home Assistant.** Settings, Devices and services, Wyoming: host
`worker2.tptpt.in`, port `10300` ([the relay](#the-relay)). The node the pod
runs on, same port, is the ears alone, without relief
([by address](#home-assistant)). Then the speech-to-text of an
Assist pipeline.
