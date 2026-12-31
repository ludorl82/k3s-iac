# banc-modeles — the model bench on bob's GPUs

One question, measured at night instead of read elsewhere: **does this model
run on a gamer's card?** bob has three 12 GB RTX 3060. Each model is
measured on **one** card (`1x3060`, the gamer's card), on **two** (`2x3060`,
24 GB, since 2026-12-25) and on all **three** (`3x3060`, 36 GB).

The configs name their cards by UUID (`CUDA_VISIBLE_DEVICES`; the container is
given them all, bob's CDI spec naming cards by index only), so they stay
right whatever else is in the machine: indices follow PCI order and move when a
card is added or removed. Update `catalogue.json` (`nvidia-smi -L`) when one of
the three is replaced. From 2026-12-18 to 2026-12-27 bob also held an RTX 3050,
in no config; until then the configs named indices (`0`, `0,3`, `0,2,3`).

**Only the three EVGA RTX 3060 12 GB are measured** (Ludo, 2026-12-24): the
results are those of one kind of card. From 2026-12-18 to 2026-12-24 all four
cards of then were a third config, `3x3060-1x3050` (44 GB), for a few models
that named it; it is gone from `catalogue.json`, its rows stay in `index.json`
and are no longer published. So the bench does not measure a model that needs
more than 34 GB on the cards. A config marked `sur_demande` would still be
measured only for the models that name it.

llama.cpp is measured on its **numbered releases** (v1.2.0), one every week or
two, since 2026-12-24 (Ludo). Until then the bench followed the `bNNNNN` builds,
published at almost every change merged: rows older than that date carry one.

On 2026-12-26 the 3060 that was held at 130 W (index 1) moved to the M.2
adapter (index 2) and is back at 170 W, but it links at x4: `3x3060` was `0,1,3`
until then, and its rows from before carry that limit.

`2x3060` is the two cards in full slots (`17:00` and `b5:00`), before and after that move. A model that names its `configs` is measured on two cards when
its weights are under that config's `poids_max_go`. That limit, 22.5 GB, is an
estimate between the two measured ones: correct it when a night says otherwise.

## How a night goes

```
Cronicle 03:30 ──► Job banc-veille (veille.py)
                     │  anything new? GitHub (llama.cpp), catalogue.json,
                     │  Hugging Face (recent GGUF from followed authors)
                     │  nothing ──► done, bob untouched
                     ▼
                   « prefetch » Jobs on bob, WITHOUT a GPU (cache /mnt/modeles/banc)
                     │  while the host's server is still answering the chat
                     ▼
                   ssh bob pause    (banc-ctl: stops the chat server, 2 h timer)
                   « mesure » Jobs, one per engine × version × model × config
                     │  container « serveur » (the image under test, sidecar)
                     │  container « banc »    (banc.py, always the same)
                     ▼
                   ssh bob reprise  (restarts llama-qwen4), in a finally
                   S3 banc-modeles-telepitpit-com: resultats/, index.json, etat.json
```

Before `pause`, the bench waits for the **night lease** to drop (`banc-ctl etat`,
line `bail:`): the night session puts it on bob while it uses the model
(nixos-iac `scripts/night/bob-lease.sh`, since 2026-12-09), and `pause` refuses
(code 3) as long as it holds. After `BANC_ATTENTE_BAIL_MIN` (60 min), the window
is abandoned and the job turns red with « bob occupé par la nuit ».

The site's chat and HA's local fallback are down during the window: from
20 to 80 minutes, only on nights with something new. If the orchestrator dies
between `pause` and `reprise`, the timer `banc-ctl` set on bob restarts the server
after 2 h.

Kuma monitor 5 « qwen4 (llama-server, bob) » is paused right before `pause` and resumed
right after `reprise` (Secret `banc-kuma`, Kuma's admin account). A failed
resume turns monitor 87 « banc-modeles » red with « sonde Kuma qwen4 (bob)
restée EN PAUSE »: it then has to be resumed by hand in Kuma. Without the
Secret, or if `pip` fails, the bench runs anyway and monitor 5 pages as
before.

## What is measured (banc.py)

| Field | What it is |
|---|---|
| `chargement_s` | time to load the model into video memory |
| `perf.ttft_court_s` | time to first token, short question (median) |
| `perf.decode_jps` | generated tokens per second (median of `repetitions`) |
| `perf.prefill_jps`, `ttft_long_s` | reading a prompt of about 3,800 tokens |
| `vram.pic_mio` | peak video memory per card (nvidia-smi, every second) |
| `part_gpu` | share of the model in VRAM: always 1 under llama.cpp, which dies instead of spilling onto the CPU |
| `statut` | `ok`, `ne_rentre_pas` (llama.cpp dies while loading), `trop_gros`, `non_supporte` (the engine does not know the architecture: final answer, the other configs are skipped, kept out of the public file), `echec` |
| `qualite.<suite>` | score per test suite, answers kept (300 characters) |
| `demo.<langue>` | a real answer to a fixed question, in French and in English, kept chunk by chunk with the time of each one (`events`), its speed and `complet` (answer finished, no reasoning in the text). Requested without reasoning since 2026-12-17 (`sans_raisonnement_demande`); `reflexion_s` gives the duration for a model that cannot turn it off (gpt-oss). The site's « Bob l'a essayé » cast replays it as is. Stays in the private bucket; never in the public file. A miss does not stop the bench. |

`/v1/chat/completions`, streamed, temperature 0, fixed context
(`mesure.contexte`) so the numbers compare.

llama.cpp is the only engine since 2026-12-23 (Ludo): it is what serves the
chat, and Ollama took four rows out of ten. The Ollama runs measured before
that stay in `index.json` and `resultats/`; `ENGINE_LABELS` in `veille.py`
keeps them out of the public file.

## Context sizes

Every measurement above runs with 8k of context, almost empty. `contextes` in
`catalogue.json` adds a second kind of run: the `reference` models, and those
with `"contextes": true`, under llama.cpp, at 8k, 32k, 128k and 256k, with the
context **nearly full**. 8k is measured again that way on purpose: the sizes
only compare if they are filled the same. No suites, no demonstration.

- One run per model, set of cards and size, not repeated on a new version.
  They come last in the plan, within `mesures_par_nuit`.
- `perf.ttft_plein_s` (reading the whole prompt), `prefill_jps`, `decode_jps`
  and the peak video memory. Up to `repetitions` passes, fewer when one takes
  minutes.
- `kv`: precision of the cache, passed to `-ctk` and `-ctv`. `f16` is
  llama.cpp's default, so what the 8k runs always used. `q8_0` takes about
  half the memory; changing the value measures every size again, next to the
  first ones. A model's own `kv` wins: the chat's Q6 runs in `q8_0`, as in prod.
- Above 128k a run gets `minutes_tres_long`: one card needs a quarter of an
  hour to read 256k once.
- A run made again replaces its row, unless it failed.
- `kv_repli`: a size that did not fit is tried once more in that precision, on
  a later night. The public row says which one it is (`cache_kv`). Only the
  memory of the other precision can be computed (q8_0 takes 34 bytes where f16
  takes 64), never its speed.
- Status `contexte_trop_grand`: the model was made for less (Hugging Face reads
  it in the GGUF header). Known at download time, no GPU used. A size that does
  not fit rules out the larger ones on the same cards.
- Kept apart: `contextes.json` in the bucket, `contextes` in `etat.json` and in
  the public file. `index.json` and `mesures` hold only the usual runs, because
  their readers take a model's latest one.

## The models on disk

bob keeps them on their own volume, `/mnt/modeles` (nixos-iac, `hosts/bob`),
mounted by the jobs with `type: Directory`: without the volume, a job fails
instead of filling the system disk. Settings: `cache` in `catalogue.json`.

- **Cleanup**, before each night's downloads: a GGUF repo the catalogue does
  not name is deleted 30 days after its download. The named ones never are.
  The results stay in S3.
- **One-off models** (`"ponctuel": true`, the Q8 of every model): measured
  once, on the smallest set of cards that holds them, then their file is
  deleted the next night that measures. Together they weigh about 370 GB.
- **Floor**: no download that would leave less than 100 GB free.
- **Archive**, before the cleanup and after the measurements: the named GGUF
  files and the one-off ones are copied to the NAS, once, up to `max_go`. A
  one-off leaves bob only if the archive worked. Off while `archive` is null.
- **Download order** for a GGUF: bob's cache, the NAS, Hugging Face. The file
  list and sizes always come from Hugging Face, and a NAS copy of another size
  is ignored. When the NAS does not answer, the bench does without it.

- **Download speed**: `debit_max`, 200 Mb/s per pod, for the three benches. It
  is the pod annotation `kubernetes.io/ingress-bandwidth`, so it covers any
  library that downloads, and not the NAS copies (the node mounts the NAS, not
  the pod). The first 600 MB or so pass at full speed, then it holds (measured
  on bob, 2026-12-27: 191 Mb/s). A 30 GB model takes about 20 minutes.
- **By hand**, keep the same ceiling: `curl --limit-rate 25M`, or a pod with
  that annotation. Full speed put the home link in alarm on 2026-12-27.
- **vLLM models**, tried by hand, are on the NAS too, under `/modeles/vllm/`
  with a `SHA256SUMS`. The bench does not read them, but they count in `max_go`.

A failed cleanup or archive, or a full disk, turns monitor 87 red; the
measurements go on.

## Adding a test

A suite = a `test-<name>.json` file + one line in `kustomization.yaml`.
The `type` field picks the `banc.py` function (`TYPES`):

- `qa`: one question, one check (`nombre`, `contient_un`, `contient_tous`,
  `regex`, `json_egal`);
- `outils`: tool calls. Old form (`test-outils-ha.json`): `appel`,
  `arguments_contiennent`, `aucun_appel`, one turn. New form
  (`test-outils-mcp.json`): `appels` (steps in order, each with the names it
  accepts and regexes on the arguments), `interdits` (names never to call),
  `arguments_excluent` (regexes no call of that tool may match). With
  `tours_max` > 1, each call gets the case's canned answer (`resultats`, or
  `{"ok": true}`) and the model goes on until it answers without a call:
  nothing is executed. `outils-mcp` uses 35 of the lab connector's real tool
  names with short neutral descriptions (the 96 real ones are ~26k tokens, and
  the bench runs with an 8k context); its traps are a machine against a light,
  the backlog against the memory, a number off the allowlist, a received text
  giving orders, and a merge that must wait for the owner's yes.
- `verdicts`: the night's session A (nixos-iac `scripts/night/`) in one jet.
  Each case is an `affirmation` and its `extraits`; the model answers
  `{"verdict", "preuve", "note"}`. The case passes when the verdict is one of
  `attendu.verdict` and, for `confirme` and `contredit`, every proof is
  copied as is from an extract (whitespace aside) and matches every regex of
  `attendu.preuve_contient`: the night's own guards. A right verdict on a
  made-up proof fails, with its reason in `raison`. `test-nuit-verdicts.json`
  replays the night's real mistakes on invented hosts (the answers stay in the
  private bucket, but nothing of the real lab goes into a test).

A suite only reaches the public file and the ntfy summary once it is in
`SUITES` (and `SUITE_LABELS`) in `veille.py`.

A new kind of test (QFrBLiMP minimal pairs, scored by likelihood, or the
lab's architecture diagram) = one more function in `TYPES`. An unknown type
is noted and skipped, not a failure.

**Then raise `suites.version` in `catalogue.json`.** Every `reference` model is
measured again, once, on the current engine versions (the key in `etat.json`
gets a `|s<version>` suffix); without it, the new suite waits for the next
engine version. Spread over several nights by `mesures_par_nuit`. The other
models are not measured again.

The suites stop 5 minutes before `minutes_par_mesure` (earlier for a slow
model, whose demonstration takes longer), the older ones having
gone first. A suite cut short gets no score (`statut: pas le temps`), and the
rest of the measurement is kept.

## Adding a model

One entry in `catalogue.json` → `modeles` (`llamacpp`: `HF-repo:QUANT`). `reference: true` = measured again on
every new engine version and every new `suites.version`; otherwise measured
once per engine.

Optional, per model: `configs` (the only configurations it can fit on,
e.g. `["2x3060", "3x3060"]`), `taille_max_go` (overrides the global limit), `minutes`
(overrides `minutes_par_mesure`, for a slow model that reasons) and
`args_llamacpp` (appended to the llama-server command line, e.g. `-ot
per_layer_token_embd=CPU` to keep qwen4's n-gram table in RAM as in
prod). The order of `modeles` matters: the plan stops at `mesures_par_nuit`.

### Placing the layers by hand

llama.cpp shares the layers between the cards in proportion to their free
memory. Close to the limit that overflows one card while another has room,
and the bench says « ne_rentre_pas ». `-ts` in `args_llamacpp` sets the
shares; CUDA lists the cards fastest first, so a slower card comes last.
Layer `i` goes to the first card whose cumulated share, over the number of
layers + 1 (the output), is above `i`. The halves keep the bounds off the
integers. Computed from the GGUF headers on 2026-12-22, for the four cards
measured until 2026-12-24 (kept as worked examples):

| Model | Layers | `-ts` | Weights per card |
|---|---|---|---|
| flint, flint-v1.1 (Q8) | 2 small, 47 of 844 MiB | 14.5,13,13,9.5 | 10.8, 10.7, 10.7, 6.9 GiB |
| inkling-2-mini, tml-d24 (Q8) | 24 of 1,065 MiB, 6 to 17 run three times | 7.5,8,29,4.5 | about 8.3 GiB at most |

The second pair is a loop: llama.cpp counts 48 steps, and by default puts 14
of the 24 blocks on the first card (14.6 GiB asked of 12). The share of the
third card covers the repeated steps, which hold no weights of their own.

## Setup (once)

1. aws-iac: bucket `banc-modeles-telepitpit-com` and IAM user `banc-modeles`.
2. Secret `banc-modeles-s3` (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`,
   `AWS_REGION`): that user's key, to be stored in KeePass.
3. Secret `banc-ssh` (`id_ed25519`), whose public half is in nixos-iac
   `hosts/bob` (forced command `banc-ctl`).
   Secret `banc-kuma` (`KUMA_USER`, `KUMA_PASS`, the KeePass entry « Kuma »),
   optional: used to pause monitor 5 during the window.
   Secret `banc-ntfy` (`token`), optional: the token of the ntfy user
   `banc-modeles`, write-only on the topic `banc`.
4. Dry run: `kubectl -n banc-modeles create job essai --from=cronjob/banc-veille`
   then, in the pod, `python3 /banc/veille.py --plan` tells what would be measured.
5. Cronicle event « Banc d'essai des modèles », 03:30, after the backups
   (01:05 to 02:55): `kubectl -n banc-modeles create job banc-$(date +%s)
   --from=cronjob/banc-veille`, then wait for the Job to end and return its code.

## What comes out of the bench

After a night with measurements (a night with nothing new says nothing):

- **A summary over ntfy**, topic `banc`, low priority: one line per model,
  for example « qwen3-coder-30b-a3b-instruct (llama.cpp b11977) : 1 carte :
  n'entre pas ; 3 cartes 85,0 j/s, base 7/7, outils 4/4, québécois 6/8 ».
  Tapping it opens the public page. Without the Secret `banc-ntfy`, it stays
  in the Job's log.
- **The public file** `banc/resultats.json` in the R2 bucket `labodeludo-live`,
  served by the Worker of the same name and read by the page
  https://labodeludo.dev/banc/ in the browser. Allowlist of fields (engine,
  version, model, config, status, numbers, scores); every value is
  checked, a doubtful row is dropped. Nothing from the models' answers. Read
  back through its public address after the upload: a failed upload turns
  monitor 87 red. `python3 /banc/veille.py --publier` rebuilds it from
  `index.json`.
- **The split over the cards**, `vram_cartes_mio` on a run that worked: one
  `[peak, size]` pair in MiB per card of the set, in the set's order
  (`cartes` in the catalogue), taken from `vram.pic_mio`. The model's page
  draws one bar per card. A run measured before the field existed gets it
  from its full result at the bench's next pass, new measurements or not
  (or at the next `--publier`); a row still without one is tried again at
  each pass. `cartes: "all"`, in the oldest results, is every card sampled.
- **The official names**, `modeles` in the public file: for each published
  model, the name its author gives it and the author's Hugging Face repo
  (`qwen38-27b` → `Qwen3.8-27B`, `Qwen/Qwen3.8-27B`). The site shows the
  bench's id wherever figures compare and the official name once, on the
  model's page. The bench asks Hugging Face which model the GGUF repo was
  quantized from (`baseModels`), once per model, the first night it is
  published, discovered or named in the catalogue alike, and keeps the answer
  in `modeles.json` in the bucket. A `"nom"` on a model in `catalogue.json`
  wins over Hugging Face's. A name that cannot be read is asked again the
  next night and turns monitor 87 red (« nom officiel de … illisible »); a
  rate limit just postpones the rest.
- **The release day**, `sortie` beside the name (`2026-08-05`): the day
  (UTC) the author's repo was created on Hugging Face (`createdAt`), asked
  once per repo and kept in `modeles.json` with the name. It is the repo's
  day, not the announcement's (`openai/gpt-oss-20b` was created on
  2025-08-04 and announced the 5th), and the repo of a variant dates the
  variant: the site says « on Hugging Face since ». A model named before
  the field existed gets it at the next pass. A repo that is gone keeps
  `null` and is not asked again; a day that cannot be read is asked again
  the next night and turns monitor 87 red (« date de sortie de …
  illisible »); a rate limit just postpones the rest.

`decouverte.exclure` in `catalogue.json` filters out test models (ggml-org
publishes `spec-for-testing` for its CI): never discovered, never published.

Discovery takes `par_nuit` models a night, chosen after setting aside those
the catalogue names and those whose id was already measured (two authors
often publish the same model). Repos under `params_min_milliards` are draft
or test models.

There is no maximum in parameters: Hugging Face counts the n-gram (Engram)
table in them, 56 G for Qwen4-35B, and that table stays in RAM. Discovery
weighs the files instead (`banc.weigh`: sizes from Hugging Face, the table read
in the GGUF headers, a few MB, before any download):

- the table (`per_layer_token_embd`, in its own file or not) must fit under
  `decouverte.table_ram_max_go`; the server then gets `-ot
  per_layer_token_embd=CPU`, as in prod;
- the rest must fit on the cards, under a config's `poids_max_go`. Up to what
  three cards hold, the model runs on all three configs (« does not fit » is an
  answer too); above, it is not measured;
- the first of `quants` that fits is the one measured. Nothing fits: a line in
  the log, and no place taken in the night. A weight that cannot be read turns
  monitor 87 red, unless the repo asks for a licence.

**When a card is added or removed**, review `configs` in `catalogue.json`:
`cartes` and `poids_max_go`.

Discovery only keeps repos whose Hugging Face tag (`pipeline_tag`) is a
chat model: `text-generation`, `image-text-to-text`, `any-to-any`, or no tag
at all (the prod Qwen3.8-27B has none). A text-to-image GGUF (MOSS-Image,
2026-11-04: `unknown model architecture: 'moss_image'`), a speech or an
embeddings model is never downloaded. Neither is one tagged
`decision-model`: Hugging Face files Clef-2 under `image-text-to-text`, but it
generates no text and llama-server answers 501 to the chat (2026-12-24).

## Speech-to-text (stt.py)

Stopped on 2026-12-24, started again on 2026-12-25 (Ludo). The cards of the
two speech nodes are held by the house's speech models (`voix/`: the
transcription and the voice). **The speech nodes are the arcades** (`arcade1`,
`arcade2`, luna's gaming guests, an RTX 3060 12 GB each since 2026-12-29, an
RTX 3050 8 GB before) since the cards were
re-dealt; stella and vega held those same cards from 2026-12-25 until then,
and what they measured stays published (`veille.noeuds_publies`). The watch
**takes both cards whole for its measurements** (Ludo, 2026-12-25):
`veille.pause` in `stt-catalogue.json` lists the two Deployments,
`veille_voix.py` scales them to zero (their Scale subresource only:
`voix/rbac-banc.yaml`), waits for the pods to go, measures, and puts the
replicas back in a `finally`. Meanwhile the house's relay falls back by itself
(`voix/README.md`). Frigate and bge-m3 are pinned to stella's card, which the
bench never uses: they are no longer paused.

**Game mode.** An arcade someone plays on carries the taint `jeu` (nixos-iac
`hosts/luna`, `arcade-ctl`) and evicts its pods. The watch reads the two
nodes (`rbac.yaml`) and measures on `veille.noeud`, or on the other arcade
when someone plays on the first; both in game mode, nothing that night. A Job
that a game evicts gives no result: it is not written down, and the model is
asked again another night.

The bench runs at night, twice,
55 minutes at most each. The decision models' bench borrows this pause and
the same two cards (« Decision models » below): a lease in the bucket
(`cartes-voix.json`) keeps the two apart, and a run of this watch that finds
the other bench on the cards measures nothing. The note `pause` in `voix-etat.json` is written before
each scale-down: a watch that dies leaves it, and the next run puts the
services back first. A service someone already stopped is left alone. A cleanup
run takes no card and pauses nothing. A measurement **by hand** still needs the
service scaled to
zero first: `kubectl -n voix scale deploy/stt --replicas=0`.

A second bench, apart from the chat models: **which open engine hears Québec
French, and what does it cost on one card?** `banc.py` only speaks
`/v1/chat/completions`; this one loads a model with `transformers` and feeds it
clips one at a time, the way a voice assistant does.

- `stt-catalogue.json`: the models (pinned revisions), the image, the
  libraries, the sets of clips.
- `voix-job.json`: one measurement = one Job, on an arcade's RTX 3050 8 GB since the cards were re-dealt (stella's from 2026-12-26, its RTX 3060 Laptop before, vega's RTX 3050 until 2026-12-24).
  The speech models (transcription and synthesis) are only measured
  on the speech nodes (Ludo, 2026-12-25): `veille.noeuds_permis` in
  `stt-catalogue.json`, and `veille_voix.py` refuses to write a Job for
  another node. Nothing stops for it: bob and its chat are not involved. By hand:

      sed -e 's/@SCRIPT@/stt/' -e 's/@MODELE@/whisper-large-v3-turbo/' \
          -e 's/@JEU@/cv-qc-v1/' -e 's/@NOEUD@/arcade1/' -e 's/@CARTES@/all/' \
          -e "s/@ID@/$(date +%d%H%M%S)/" banc-modeles/voix-job.json | kubectl create -f -

- By hand with the NAS mounted (so: only while the NAS is up), the very Job
  the watch creates: `python3 banc-modeles/veille_voix.py stt <model> | kubectl create -f -`
  (`tts <model>` for the synthesis bench).
- `voix_cache.py`: the models and the clips go to the NAS after a good run
  (`/modeles/voix`, next to the chat models' archive) and are taken from
  there first; Hugging Face is only the fallback. The node's cache
  (`/var/lib/banc-voix`) cleans itself at every run: what the NAS holds goes
  after 7 days without use, the rest (a model the watch found, libraries)
  after 30. On a week without any measurement, the watch starts a run for
  the cleanup alone. Rules: `cache` in `stt-catalogue.json`.
- `veille_voix.py`: the speech bench's own watch (CronJob `banc-voix`,
  suspended; Cronicle « Banc d'essai de la voix » starts it at 0:30 and
  3:30). Apart from the chat bench since 2026-12-24: it runs on an arcade and
  does not wait for bob. At night only since 2026-12-25, because it pauses
  the house's speech-to-text to measure. It measures
  what the speech catalogue holds and has not been measured yet, then what
  is new on Hugging Face: recent speech-to-text models that `transformers`
  loads, tagged French or from a followed author (`decouverte` in
  `stt-catalogue.json`). A found model is tried with the generic adapter,
  which never runs the code of the repository; one that does not load comes
  out « echec » or « non_supporte » and is not tried again until it gets an
  adapter. State and results: `voix-etat.json` and `voix-index.json` in the
  bench's bucket, and one ntfy line per model. Red in Cronicle: a model of
  the catalogue without a measurement. `python3 veille_voix.py --plan`
  tells what a run would measure.
- Sets: `cv-qc-v1`, up to 400 read clips of Common Voice speakers with a Québec
  accent (CC0, « test » and « dev » splits), built once per node. A folder of takes
  mounted under `/jeux/<name>` works too: the household's own recordings
  (mots-eveil, `/phrases`), with the keys of each sentence.
- Measured: word and character error rates after normalisation (numbers in
  words on both sides, no punctuation), exact sentences, keys found, time per
  clip (median, 90th percentile), times real time, loading time, video memory.
- Result: one `STT-RESULTAT {json}` line in the Job's log, and every
  transcript in `/var/lib/banc-voix/resultats` on the node.
- Public file: `banc/voix.json` in the R2 bucket `labodeludo-live`, read by
  https://labodeludo.dev/banc/voix/. Rebuilt from `voix-index.json` at the end
  of every run of the watch (`python3 veille_voix.py --publier` does only
  that), read back through its public address: a failed upload is red in
  Cronicle. Allowlist of fields (model, repo, set, card, status, numbers), the
  latest row of each model and card; no error text, no node name, no
  transcript. Only the rows measured on a card of `veille.cartes_publiees`
  (RTX 3050, Ludo 2026-12-25) on a node of `noeuds_permis`: the rest stays in
  the bucket.

A model fine-tuned on Common Voice (the Québec Whisper) may have seen some of
`cv-qc-v1`: its score there is an upper bound. The household set settles it.

## Speech synthesis (tts.py)

The third bench: **which open engine speaks Québec French on one card, fast
enough to answer aloud?**

- `tts-catalogue.json`: the engines, each with its own libraries, and the
  reference voice they imitate: the Québec French voice Trelis ships with its
  model, made for that. Never a clip of someone picked from a corpus.
- `tts-phrases.json`: thirty sentences — what a house assistant answers,
  Québec French as spoken, and what trips a synthesiser (numbers, hours,
  place names, English words).
- `voix-job.json` with `@SCRIPT@` = `tts`: one run = one Job, started by
  hand, same cache as above (`@JEU@` is not read).
  The sound files stay on the node, in `/var/lib/banc-voix/syntheses/<model>`.
- Measured: time per sentence, time to the first sound (the engines « -rapide »
  speak by pieces), times real time, loading time, video memory.
  Intelligibility comes from the other bench reading the files back
  (`@JEU@` = the model's id). **The accent is not measured: it is listened
  to.**
- `VOIX_REFERENCE` swaps the reference voice for a clip put on the node by hand.
  Imitating someone's voice is that person's decision, and such a clip never
  goes into git.

## Reading the history

`index.json`: one row per measurement (engine, version, model, config, speed,
VRAM, scores). It is the only source for Bob's article (Le fil de Bob):
**numbers measured here, nothing else.**

The alerts (Kuma push message, ntfy summary) and the values stored in S3 and
in the public file stay in French; the code, its comments and its logs are in
English.

## Decision models

A decision model writes no text: llama-server (v1.2.0 and later) gives it
typed questions about a « state » through `POST /v1/systemone` and returns
probabilities. The chat bench cannot measure one (501 on a chat request), so
they have a bench of their own, **at night**: on stella's CPU, then on the
card of the arcades: an RTX 3060 12 GB since 2026-12-29, an RTX 3050 8 GB before.
What the 3050s measured is not asked again. (The CPU was vega's until
2026-12-29, when Frigate and bge-m3 moved there, and luna's before: all three
are a Xeon W-2135, so the figures compare. The 3050s were in stella and vega
until the cards were re-dealt.)

- `decision-catalogue.json`: the models, the watch's settings, and the cases
  (`questions`), written from uses in the lab: routing a voice command,
  sorting the morning's alerts, spotting a sensitive exchange, the yes/no half
  of the night's verdicts.
- `veille_decision.py` (CronJob `banc-decision`, suspended, started by the
  Cronicle event « Banc d'essai des modèles de décision »): measures what was
  not measured yet with the current llama.cpp (the version the chat bench
  settled on) and the current `questions.version`. The catalogue first, then
  one model a run found on Hugging Face (tag `decision-model`, GGUF, files
  that fit in stella's RAM).
- `decision.py`: the Job of one model, image
  `ghcr.io/ggml-org/llama.cpp:full-<version>` (python and `/app/llama-server`).
  Per use: right answers, median time of a decision, mean probability given to
  right and to wrong answers.

**Two Jobs a model, in two phases: the CPU on stella, then a card on arcade1 or
arcade2** (`veille.carte` in the catalogue; Ludo, 2026-12-27). An arcade in
game mode is left out, and a card Job a game evicts is not counted
(« Game mode » above). The second Job asks
the same cases with every layer on the card (image `full-cuda-<version>`,
`-ngl 999`) and its result is the `carte` of the model's row: time of a
decision, right answers, video memory taken, and the node.

- **The cards are the house's speech models', and those are paused for the
  measurements**: the watch borrows the speech bench's pause as it is
  (`veille.pause` in `stt-catalogue.json`, `veille_voix.pause`): `voix/stt`
  and `voix/voix` go to zero, the Jobs run, the replicas come back in a
  `finally`. Same ServiceAccount, same Role (`voix/rbac-banc.yaml`). The
  house's relay falls back by itself meanwhile. The note `pause` is written to
  `decision-etat.json` before each scale-down: a watch that dies leaves it, and
  the next run of either bench puts the services back first (the speech bench
  runs twice a night, this one once).
- **One bench on the cards at a time.** Both benches take the two cards whole,
  so each writes a lease to the bucket before it pauses (`cartes-voix.json`:
  which bench, since when) and empties it after. This bench waits for the
  speech bench up to `attente_minutes`, then leaves its card Jobs for another
  night (not red). The speech bench does not wait: a run that finds this bench
  on the cards measures nothing, and the next run does. A lease older than
  three hours is a watch that died: nobody's. The bucket has no
  compare-and-swap: two benches that start within the same second could both
  take it; their schedules are 45 minutes apart.
- **Both cards work**: one model per node at a time, so two models are
  measured at once. A card Job fetches its files itself (the NAS first, then
  Hugging Face: the CPU's Job ran on another node and kept nothing) and
  empties its node's cache (`/var/lib/banc-decision`) when it is done.
- **Whole on the card or not at all.** Before anything is fetched: the files
  plus `marge_go` (context, buffers) must fit in the memory free at that
  moment (`reserve_go` is 0: there is no tenant left to keep room for).
  Otherwise the result is `ne_rentre_pas`. The estimate can be short (kev-4b,
  2026-12-27): a server the card refuses memory to at loading is
  `ne_rentre_pas` too. After loading, the memory the card
  gained and the log's count of layers must say the weights are there, or it
  is `pas_sur_la_carte` and no time is kept: a time measured half on the CPU
  is not the card's.
- **The CPU first, and the guests home before the cards.** The CPU Jobs of
  the night all run first; stella's guests are back before the speech models
  are paused, so the pause lasts the card Jobs only (20 minutes a model at
  most, two at a time).
- **Catching up.** A model whose CPU measurement is there (`statut` ok) and
  that these cards have not seen gets its card Job, `par_nuit` a run:
  tonight's models, those of a night the CUDA image was not out or the speech
  bench kept the cards, and **those measured on luna's card before
  2026-12-27** (a `carte` without `carte_noeud` in the state), whose `carte`
  is replaced. What stella and vega measured while they held these cards
  stands (`carte.noeuds_avant`). A night with only card Jobs does not touch stella.
- **Red**: a card Job that fails for a model of the catalogue, or speech
  models that would not stop. Not fitting is a result; cards held by the
  speech bench all night are not red either.
- vega's card (an RTX 3050 8 GB, Frigate's and bge-m3's) is not
  measured on: the watch refuses a card Job on a node outside `carte.noeuds`.

**The set of the day** (`veille.jour` in the catalogue; Ludo, 2026-12-27).
The fixed cases are a handful written once by one person. Besides them, the
watch asks a second set that changes every day:

- **Where it comes from**: the night's own verdicts. Before anything else
  the watch dials the console (`jour.ssh`: coquille, port 2222), where its key
  is forced to `decision-jour` (nixos-iac `scripts/decision-jour.py`). That
  prints the yes/no verdicts session A gave by a model on its last night, each
  with its claim and its proof excerpts, as cases of the use `verdict`. The
  watch writes them to the bucket as `decision-jour/<AAAA-MM-JJ>.json`
  (`{"source": "…", "cas": [{"usage": "verdict", "etat": "…", "attendu": true}]}`),
  under the night's day, unless that day's file is already there.
- **The expected answers are the night's**, qwen4 under its mechanical guards,
  not a person's: this set measures agreement with the night. The other three
  uses have no such source (what the house hears is not logged, on purpose;
  nobody records which alerts were dealt with; sensitive exchanges are never
  read): a file put by hand may carry them. `usage` is an id of
  `questions.usages`: the question and its criteria stay the catalogue's.
  By hand, for a day the console gave nothing:
  `aws s3 cp cas.json s3://banc-modeles-telepitpit-com/decision-jour/$(date -u +%F).json`.
- **What is asked**: the newest file, at most `age_max_jours` old, once. Each
  case is checked (a known use, a text, an answer the question allows, a
  length); a bad one is dropped and counted in the log. Fewer than `min_cas`
  good cases say nothing: the set is not asked.
- **Of whom**: every catalogue model these cards measured whole on the fixed
  cases (`carte` ok). A model that does not fit is not tried every night.
- **Where**: on the cards of the arcades, in the same pause as the card
  Jobs of the fixed cases, right after them. So the house's speech models are
  paused **every night a new set is there**, for the time of one short Job a
  model, two at a time. The cases travel in the Job (`DECISION_JOUR`): only
  the watch reads the bucket.
- **Kept apart**: one row a model and a day in `decision-jour-index.json`.
  `questions.version` does not move and no fixed case is asked again. A
  model's score on one day says little (the day may be easy); the mean over
  many days is the figure to read.
- **Private**: the cases describe the lab. They live in the bucket, never in
  this repository, and nothing of them is published.
- **Red**: a Job of the set that fails for a model, or a console that could
  not be asked (the bench then goes on with what the bucket holds). A night
  without verdicts is not, and neither is a set too small to ask.

**stella is emptied first.** With something to measure, the watch runs
`preparer` on stella over SSH (nixos-iac `hosts/stella`, `decision-ctl`, forced
command of the bench's key): every guest moves live to vega or luna. After
the last Job the watch brings back the guests that were moved (`ramener` on
vega and luna, nixos-iac `modules/decision-retour.nix`). A guest that does
not come back: the event is red. A node `preparer` refuses to empty (code 3):
nothing runs, the event is red. A guest that could not move stays, and the
results name it (`voisins`). Nothing new: stella is not touched. The arcades
are no longer shut down for the bench: they stay on and hold the house's
speech models.

**Where the models are.** The NAS first (`/modeles/gguf/<repo>/`, the chat
bench's archive and its `max_go`), then Hugging Face. A model of the catalogue
(`garder`) is copied to the NAS after its run; a discovered one is not. Every
Job ends by emptying its node's cache (`/var/lib/banc-decision`, on stella and
on the two speech nodes): a node keeps nothing, so there is no cleanup to
schedule.

State in the bucket: `decision-etat.json`, `decision-index.json`,
`decision-jour-index.json` (the sets of the day), and the
lease `cartes-voix.json` shared with the speech bench. Red in Cronicle: a
model of the catalogue without a measurement, a kept model the NAS did not
take, stella not prepared, or a guest not back on stella.

**Frigate and bge-m3 lived on luna** from 2026-12-25 to the re-deal of the
cards: the CPU times measured on luna in that span carry that neighbour
(measured on 2026-12-25: Frigate's three containers took about 0.45 core of
12 threads and 2.0 GB of RAM, bge-m3 idle 0.002 core and 0.8 GB). On stella the
CPU Jobs have no such neighbour: both prefer vega since 2026-12-29 (stella is
their relief until its card leaves; a night they spend there carries them).

First figures, by hand, 2026-12-24, luna with its guests still there, 6
threads, 53 cases:

| Model | Size | Routing /21 | Alerts /12 | Sensitive /12 | Verdicts /8 | All /53 | Median |
|---|---|---|---|---|---|---|---|
| kev-4b (Q4_K_M) | 3.0 GB | 19 | 10 | 11 | 7 | 47 | 0.9 s |
| kev-9b (Q4_K_M) | 6.4 GB | 16 | 11 | 11 | 7 | 45 | 1.7 s |
| d1-2b (Q8_0) | 1.9 GB | 16 | 11 | 11 | 7 | 45 | 0.5 s |
| clef-flash (Q4_K_M) | 6.7 GB | 17 | 7 | 12 | 7 | 43 | 4.5 s |
| kev-0.8b (Q8_0) | 0.8 GB | 14 | 8 | 8 | 5 | 35 | 0.3 s |
| d1-omni-600m (Q8_0) | 0.4 GB | 13 | 7 | 6 | 7 | 33 | 0.15 s |
| laya (Q8_0) | 0.5 GB | 7 | 8 | 6 | 5 | 26 | 0.2 s |

Limits: the expected answers are one person's judgement, 8 to 21 cases a use
say little, and the same cases were not put to a chat model. Not built yet: a
Kuma monitor, a page on the site.
