# mots-eveil — our wake words, recorded and trained at home

The Voice PE « Ok Bob » model (July 2026) was trained only on Google fr-CA
synthetic voices. It often misses some of the voices in the house and
sometimes wakes up during a conversation at the table. This folder adds what
was missing: **real recordings**, **negatives from the house**, and a
training recipe that is **reproducible and reusable for any word**.

Private use, for the people of the house only (Ludo's decisions,
2026-11-02, task t20261102-154313-jy0e). This is not a service: the public
side is on hold (labo backlog.md).

## 1. The recording page: https://eveil.tptpt.net

Behind Cloudflare Access (the two Google accounts). On the page:

- **The word**: the phrase in large print, an instruction that changes (close up, at 2 m, back
  turned, whispered, loud, fast, tired, TV on, next room), a
  delay before the take, and a **hands-free series of 5** (a beep before each
  take) for the distances. You listen back, keep or redo. A bar
  shows progress (50 recordings targeted per person).
- **Near phrases**: « OK bonne nuit », « au bout », « Bobby »… which must
  not wake the device (3 recordings per phrase).
  Since 2026-11-12, « OK, ben », « ok ben », « OK ben là », « OK bon »… are
  among them (false wake in the dining room, with both models). The
  `ok_bob` card receives them only once (`negatifs_v`); a negative removed
  afterwards does not come back.
- **Ambience**: the device set on the table during a meal or near the
  TV sends a chunk every 30 s. It serves every word.
- **The immediate verdict**: if the word already has a model, it listens to each recording
  and the page says « entendu » or « PAS entendu », with the probability and the
  threshold. In the ambience, a false detection is flagged.
- **My recordings** (« Mes prises »): listen, delete a recording, or delete everything (type
  EFFACER). Everyone sees only their own recordings.
- **New word** (Ludo only): the phrase, other spellings for the
  speech synthesis, and the list of near phrases.

The audio is requested **raw** from the browser (no echo cancellation, no
noise reduction, no automatic gain), brought down to 16 kHz mono 16-bit in
the page, and checked on the spot (too low, clipped, silence, cut-off end) then by
the server (format, duration).

- **Wake-ups** (Ludo only): the 2.5 s before each aria wake-up,
  nothing after. You listen to them, then mark them « faux réveil » (they
  become negatives of the word, in `prises/<mot>/aria/negatif/`) or
  delete them. Not sorted within 14 days: deleted.

- **Meals** (with the consent of the people recorded): the dining-room
  Voice PE sends its microphone to bob within set time slots, over a limited
  period (`repas.yaml`, `repas/recepteur.py`). The audio is written in
  30 s chunks in `ambiance/salle-a-manger/`, then deleted 60 days after the end. A wake-up (the Voice PE goes quiet) drops the chunk in
  progress and the 3 s before it.

### Sentences for speech-to-text: /phrases

Same address, same accounts, another purpose: the sentences of
`captation/phrases.json` (household commands in Québec French), recorded to
compare speech-to-text engines on our own voices, microphones and noise.

- Four conditions (close, 2 to 3 m, noisy kitchen, TV on); a take ends by
  itself after a silence, and a hands-free series goes through 10 sentences.
- « Phrase libre »: say anything, then write what was said.
- The text of each take can be corrected: `dit` is the reference an engine is
  scored on, `texte` is only what was asked. `cles` in `phrases.json` lists what
  a transcript must get right (numbers, acronyms, Québec words).
- Same privacy as the rest: pseudonyms, everyone sees only their own, deleted
  apart from the wake words. The trainer never reads this folder.

**The voice of Bob** (`captation/voix.json`, `?jeu=voix-bob-v1`), for the
administrator only: 100 original lines read in character, in two tones, to
build a synthetic voice from his own voice (zero-shot cloning or fine-tuning),
by his decision of 2026-12-23. Kept at the microphone's rate (44.1 or 48 kHz)
instead of 16 kHz. Another account neither sees the set nor can post to it.
Nobody else's voice goes there.

### Where the voices go

Only to the NAS, PVC `mots-eveil` (nfs-client), until Ludo
deletes them. Not S3, not git, not bob's disk.

```
mots/<mot>/fiche.json                       phrase, spelling variants, near phrases
prises/<mot>/<locuteur>/positif|negatif/    <id>.wav + <id>.json (instruction, levels, verdict)
ambiance/<locuteur>/<jour>/                 <id>.wav + <id>.json (place, verdict of each word)
phrases/<jeu>/<locuteur>/<condition>/       <id>.wav + <id>.json (sentence asked, what was said)
modeles/<mot>/actuel/<mot>.json + .tflite   the model that gives the verdict
reveils/<appareil>/<jour>/                  <id>.wav + <id>.json (score, threshold), deleted after 14 days
```

People appear there as pseudonyms (`locuteur-1`, `locuteur-2`), assigned
from the Access email in the Secret, never a first name.

### Bring-up (Ludo's steps, outside git)

1. **Access application** `eveil` on `eveil.tptpt.net`: one rule per
   email with the allowed Google accounts (already Google test users
   for Frigate: just add their emails to the rule).
   Note the application's audience (AUD).
2. **Tunnel** `k3s` (adc38d86): add the rule
   `eveil.tptpt.net → https://traefik.kube-system.svc.cluster.local:443`
   (`noTLSVerify`, `originServerName: eveil.tptpt.net`). The PUT replaces the whole
   ingress array: GET first, and send all the rules back.
   Also add the CNAME `eveil` → `adc38d86-….cfargotunnel.com`.
3. **Secret** (never displayed, never in a file):
   ```sh
   kubectl -n mots-eveil create secret generic mots-eveil-acces \
     --from-literal=aud="$AUD" \
     --from-literal=admin="$COURRIEL_LUDO" \
     --from-literal=locuteurs="{\"$COURRIEL_LUDO\":\"locuteur-1\",\"$COURRIEL_2\":\"locuteur-2\"}"
   ```
4. **The current « Ok Bob » model**, for the verdict (the Voice PE one,
   `bob:~/voice-pe-build/models/`):
   ```sh
   P=$(kubectl -n mots-eveil get pod -l app=captation -o name | head -1)
   kubectl -n mots-eveil exec "$P" -- mkdir -p /donnees/modeles/ok_bob/actuel
   ssh bob 'tar -C ~/voice-pe-build/models -c ok_bob.json ok_bob.tflite' \
     | kubectl -n mots-eveil exec -i "$P" -- tar -C /donnees/modeles/ok_bob/actuel -x
   ```
   The hourly Access audit (access-audit/) will check on its own that the name is
   properly protected.

Without the Secret, the page starts and refuses everything (403). Without pymicro-wakeword
(PyPI unreachable at startup), it works, without a verdict.

### Local trial

```sh
EVEIL_ESSAI_COURRIEL=moi@essai EVEIL_ECOUTE=127.0.0.1 \
EVEIL_LOCUTEURS='{"moi@essai":"locuteur-1"}' EVEIL_ADMIN=moi@essai \
EVEIL_DONNEES=/tmp/eveil EVEIL_STATIQUE=mots-eveil/captation PORT=18080 \
python3 -I mots-eveil/captation/server.py
```

Trial mode skips Access and refuses to start anywhere other than 127.0.0.1.
The microphone requires https, except on `localhost`: open `http://localhost:18080`.

## 2. The trainer (entraineur/entrainer.py, entraineur.yaml)

For any word that has a card (`fiche.json`). It is started in two steps:

1. on the page, **« Entraîner ce mot »** (Ludo only) writes
   `mots/<mot>/demande.json`;
2. the Cronicle event **« Entraîner les mots d'éveil »** (every evening at
   23:00, or right away with « lancer » in Cronicle or `cronicle_lancer`
   from the app) creates the Job:
   `kubectl create job -n mots-eveil --from=cronjob/mots-eveil-entrainer mots-eveil-entrainer-$(date +%Y%m%d%H%M)`.
   With no request, the Job exits in a few seconds.

What a training run does:

| Step | What | Where |
|---|---|---|
| preload | room echoes (MIT), noise (AudioSet, FMA), microWakeWord's official negatives, read French speech (MLS: ~40 h to learn, 6 h to choose, ~20 h to measure, different speakers) | bob's cache, once |
| synthesis | every Google fr-CA voice × spellings and punctuation × 3 speeds × 3 pitches (except Chirp), and the near phrases | bob's cache, never billed twice |
| real recordings | 70 % training, 10 % validation, 20 % evaluation, by a stable fingerprint of the file; 6 augmented repetitions, weight 3 | NAS, read in place |
| features | microWakeWord spectrograms; the house ambience is the background for the positives AND a negative; the other words' recordings are negatives | workdir, deleted at the end |
| GPU | waits until the 3 cards have been idle for 5 min, the 27B loaded, outside the bench window (03:15–06:30), then ONE card, TensorFlow capped at 3 GB | bob |
| training | microWakeWord's `mixednet`, 50,000 steps in three stages (rate 0.001 → 0.0005 → 0.0001, spectrogram masking except in the last), **three variants** (base, negatives ×2, real recordings ×2), ~0.8 GPU-hour each; a variant that would overlap the bench is skipped | bob |
| choice | each variant is listened to on the selection set (validation recordings, 6 h of speech, the validation ambience); the one delivered is the one that hears the most real recordings, each person counting the same, at the threshold where its false detections meet the target. Never on the test set | — |
| evaluation | pymicro-wakeword on the raw audio, like the device: misses per person, false detections per hour (house ambience, French speech), for the new model AND the current one | — |
| delivery | `modeles/<mot>/<version>/`: `.tflite`, `.json` (chosen threshold), `rapport.md`, `rapport.json`, `voice-pe.yaml` | NAS |

**The threshold is measured the way the device compares it.** ESPHome (micro_wake_word)
keeps the model's last N outputs as bytes and wakes up when their
sum exceeds level × N, level (« cran ») = int(threshold × 255). The trainer measures the whole
grid: windows N of 5, 6, 7, 8 and 10, levels from 128 to 254 (above
0.99, there remain 253 ≈ 0.992 and 254 ≈ 0.996; 255 never triggers). The
window is chosen on the selection set, the level on the test set.

`--remesurer <version>` remeasures an already delivered model with this grid, without
retraining. It writes `remesure.md`, `remesure.json`, `<mot>.remesure.json` and
`voice-pe.remesure.yaml` next to the model.

The level is the lowest one that meets the card's target
(`cible_fausses_detections_h`, 0.5 by default) over all the long audio measured.
The three Voice PE sensitivities: no measured false detection, the target,
twice the target. The report says whether the new model does at least as
well as the current one, person by person.

**Nothing is installed here.** For the page to give its verdict with the
new version: copy `modeles/<mot>/<version>/` to
`modeles/<mot>/actuel/`. For the Voice PEs and aria: a separate step (ha-iac
`/config/models` and the build; nixos-iac for aria), with Ludo's agreement.

### Bring-up (Ludo's steps, outside git)

- Secret `mots-eveil-google`, key `cle` = the « Google Cloud Ok Bob » key from
  KeePass (restricted to texttospeech):
  ```sh
  ssh worker2 'kp-get "Google Cloud Ok Bob"' \
    | kubectl -n mots-eveil create secret generic mots-eveil-google --from-file=cle=/dev/stdin
  ```
- Cronicle event « Entraîner les mots d'éveil » (category Maintenance,
  23:00, catch_up 0) with the `kubectl create job` command above.
- The first run fills the cache (~10 GB, about an hour) before it even
  waits for the GPU.

### Trial without a GPU

```sh
EVEIL_MOT=ok_bob EVEIL_DONNEES=/tmp/eveil EVEIL_CACHE=/tmp/eveil-cache \
python3 mots-eveil/entraineur/entrainer.py --essai --sans-gpu --pas 200
```

`--essai`: light preload (without AudioSet or the 6 GB of official
negatives), 4 voices, 300 steps by default. It validates the pipeline, not the quality.

## 3. The public trainer lives in its own repo

The PUBLIC version of the trainer (free Piper voices, open data, a guard
that refuses any private folder, tests, trial reports) is the public
repo `ludorl82/mots-eveil` (MIT licence). All that remains here is the hand-run trial Job, `public/essai-job.yaml`, which
downloads that repo at a pinned commit, installs the environment with its
`installer.sh` and runs the training in a throwaway namespace, without the private
PVC. The PRIVATE trainer (`entraineur/entrainer.py`, real recordings, house
ambience) does not change.
