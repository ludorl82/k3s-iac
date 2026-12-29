"""The decision models' own watch (CronJob banc-decision).

Started by Cronicle (« Banc d'essai des modèles de décision »), at night. It
shares the bucket, the NAS and the helpers of veille.py with the chat bench,
and nothing else: it does not touch bob, so it may run while the chat bench
holds bob's cards.

Measures the decision models nobody has measured yet with the current
llama.cpp and the current questions: those of decision-catalogue.json first,
then one found on Hugging Face. Two Jobs per model (decision.py inside), in
two phases:

1. The CPU's, on vega (on luna until the cards were re-dealt: the same Xeon
   W-2135, so the figures compare; luna's arcades stay on now and hold the
   house's speech models). Before the first one, vega is emptied (nixos-iac
   hosts/vega, decision-ctl « preparer »): every guest moves to stella or
   luna, so a 30 GB model has the RAM and the times mean something. After
   the last one the guests that were moved come back to vega (nixos-iac
   modules/decision-retour.nix, « ramener » on stella and luna). No new
   model = vega is not touched.
2. The card's, on the RTX 3050 8 GB of the arcades (« carte » in the
   catalogue), one model per node at a time; an arcade someone plays on is
   left out (game mode, veille_voix.in_game), and a Job a game evicts is
   not counted. Those cards hold the house's
   speech models: they are scaled to zero for the measurements and put back
   after, with the speech bench's own pause (veille_voix.py, « pause » in
   stt-catalogue.json), so the card is the model's alone. A lease in the
   bucket keeps this bench and the speech bench from holding the cards at
   once: this one waits for the other, then gives up for the night. Every
   model whose CPU measurement is there and that these cards have not seen
   is owed its card Job: tonight's, those of a night without the CUDA
   image, and those measured on luna's card before 2026-12-27. What stella
   and vega measured while they held these same cards stands
   (« carte.noeuds_avant »).

The set of the day (« jour » in the catalogue): besides the fixed cases, the
watch reads decision-jour/<day>.json in the bucket and asks its cases of
every catalogue model these cards measured, in the same pause. It first goes
for the newest set on the console (« jour.ssh »: nixos-iac
scripts/decision-jour.py, a forced command of the bench's key, which gives
the night's last verdicts as cases) and puts it in the bucket under its day;
a file somebody put there by hand for that day is left as it is. Kept apart (decision-jour-index.json): a
new set never makes the fixed cases be asked again.

State in the bench's bucket: decision-etat.json (what was tried) and
decision-index.json (every result).

`python3 veille_decision.py` is a run of the watch; `--plan` tells what it
would measure, without writing, moving or starting anything.
"""
import contextlib
import datetime as dt
import hashlib
import json
import os
import queue
import re
import subprocess
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import banc
import veille_voix

STATE = "decision-etat.json"

HERE = os.path.dirname(os.path.abspath(__file__))


def catalogue():
    with open(os.path.join(HERE, "decision-catalogue.json")) as f:
        return json.load(f)


def archive():
    """Where the NAS copy lives: the chat bench's own archive (catalogue.json)."""
    with open(os.path.join(HERE, "catalogue.json")) as f:
        return json.load(f)["cache"].get("archive")


def download_limit():
    """The chat bench's cap on a pod's downloads (veille.download_limit)."""
    with open(os.path.join(HERE, "catalogue.json")) as f:
        top = json.load(f)["cache"].get("debit_max")
    return {"kubernetes.io/ingress-bandwidth": top} if top else {}


def key(model, version, cat):
    """A model is measured once per engine version and per set of questions."""
    return f"{model['id']}|{model['source']}|{version}|q{cat['questions']['version']}"


def discoveries(cat, state, get_json, now, files=banc.gguf_files):
    """Recent decision models in GGUF from the followed authors, with the
    first quantization whose files fit in the node's RAM."""
    d = cat["decouverte"]
    known = {m["source"].split(":")[0] for m in cat["modeles"]} | set(state.get("decouverts", {}))
    ids = {m["id"] for m in cat["modeles"]}
    excluded = [re.compile(x) for x in d["exclure"]]
    found = {}
    for author in d["auteurs"]:
        url = ("https://huggingface.co/api/models?filter=decision-model&sort=createdAt&direction=-1&limit=50"
               f"&author={urllib.parse.quote(author)}&expand[]=createdAt&expand[]=downloads&expand[]=tags&expand[]=gated")
        for m in get_json(url):
            created = dt.datetime.fromisoformat(m["createdAt"].replace("Z", "+00:00"))
            name = m["id"].split("/")[-1].lower().removesuffix("-gguf")
            if (m["id"] in known or name in ids or m.get("gated") or "gguf" not in (m.get("tags") or [])
                    or any(x.search(m["id"]) for x in excluded)
                    or now - created > dt.timedelta(days=d["age_max_jours"])
                    or m.get("downloads", 0) < d["telechargements_min"]):
                continue
            found[m["id"]] = name
    kept = []
    for repo in sorted(found):
        if len(kept) == d["par_nuit"]:
            break
        for quant in d["quants"]:
            size = sum(f["size"] for f in files(repo, quant))
            if 0 < size <= d["ram_max_go"] * 1e9:
                kept.append({"id": "hf-" + found[repo], "source": f"{repo}:{quant}", "decouvert": repo,
                             "note": f"découvert sur Hugging Face, {size / 1e9:.1f} Go"})
                break
    return kept


def plan(cat, state, found, version):
    """What to measure tonight: the catalogue first, then the discoveries."""
    done = state.get("mesures", {})
    return [m for m in cat["modeles"] + found if key(m, version, cat) not in done][:cat["veille"]["par_nuit"]]


def card_owed(cat, state, version):
    """Models whose CPU measurement is there, with this engine and these
    questions, and that the cards have not seen: the catalogue's, and the
    discovered ones, which only the state remembers. A card measurement
    without its node is luna's (before 2026-12-27): asked again here. One
    from a node that held the same cards before (« noeuds_avant ») stands."""
    suffix = f"|{version}|q{cat['questions']['version']}"
    nodes = cat["veille"]["carte"]["noeuds"] + cat["veille"]["carte"].get("noeuds_avant", [])
    owed = []
    for k, m in state.get("mesures", {}).items():
        if k.endswith(suffix) and m.get("statut") == "ok" and ("carte" not in m or m.get("carte_noeud") not in nodes):
            ident, source = k.split("|")[:2]
            owed.append({"id": ident, "source": source})
    return owed


def manifest(model, version, cat, now, nas=False, card=None, day=None):
    """The Job of one model. `nas`: mount the archive; only when the NAS
    answers, a pod whose NFS server is down never starts. `card`: the node
    whose card measures it (one of « carte.noeuds »); None is the CPU's Job.
    `day`: a set of the day (daily_set); its cases are asked in place of the
    catalogue's, on a card only."""
    watch, arch = cat["veille"], archive() or {}
    on_card = watch.get("carte") or {}
    if card and card not in on_card["noeuds"]:
        raise ValueError(f"decision bench: no card Job on {card!r}, only {', '.join(on_card['noeuds'])}")
    if day and not card:
        raise ValueError("decision bench: the set of the day is asked on a card only")
    digest = hashlib.sha1(f"{key(model, version, cat)}|{card}|{(day or {}).get('date')}|{now.isoformat()}".encode()).hexdigest()[:8]
    volumes = [{"name": "cache", "hostPath": {"path": watch["cache"], "type": "DirectoryOrCreate"}},
               {"name": "scripts", "configMap": {"name": "banc-scripts"}}]
    mounts = [{"name": "cache", "mountPath": "/cache"}, {"name": "scripts", "mountPath": "/banc", "readOnly": True}]
    if nas and arch:
        volumes.append({"name": "archive", "nfs": {"server": arch["serveur"], "path": arch["chemin"]}})
        mounts.append({"name": "archive", "mountPath": "/archive"})
    env = {"DECISION_MODELE": json.dumps(model, ensure_ascii=False), "DECISION_THREADS": str(watch["fils"]),
           "DECISION_MAX_GO": str(arch.get("max_go", 0))}
    if card:
        # No nvidia.com/gpu request, like every pod on these cards (nobody
        # asks for them, so nothing would be counted): the card is the
        # model's because the watch paused what holds it.
        env.update(DECISION_CARTE="1", DECISION_CARTE_MARGE_GO=str(on_card["marge_go"]),
                   DECISION_CARTE_RESERVE_GO=str(on_card["reserve_go"]),
                   NVIDIA_VISIBLE_DEVICES="all", NVIDIA_DRIVER_CAPABILITIES="compute,utility")
    if day:
        # The cases travel in the Job: only the watch reads the bucket.
        env["DECISION_JOUR"] = json.dumps(day["usages"], ensure_ascii=False)
    minutes = on_card.get("minutes", watch["minutes"]) if card else model.get("minutes", watch["minutes"])
    if day:
        minutes = watch["jour"]["minutes"]
    mode = "decision-jour" if day else "decision-carte" if card else "decision"
    pod = {"nodeSelector": {"kubernetes.io/hostname": card or watch["noeud"]}, "restartPolicy": "Never",
           "automountServiceAccountToken": False, "volumes": volumes,
           "containers": [{"name": "decision", "image": (on_card if card else watch)["image"].format(version=version),
                           "command": ["python3", "-u", "/banc/decision.py"],
                           "env": [{"name": k, "value": v} for k, v in env.items()],
                           "volumeMounts": mounts,
                           # luna is the bench's for the night: its cores, no ceiling.
                           "resources": {"requests": {"cpu": "1" if card else str(watch["fils"]), "memory": "2Gi"}}}]}
    if card:
        pod["runtimeClassName"] = "nvidia-cdi"                # frigate/runtimeclass.yaml
        # The arcades are reserved (dedicated=voix); the game-mode taint (jeu) is never tolerated.
        pod["tolerations"] = [{"key": "dedicated", "operator": "Equal", "value": "voix", "effect": "NoSchedule"}]
    return {"apiVersion": "batch/v1", "kind": "Job",
            "metadata": {"name": f"decision-{now:%m%d}-{digest}", "namespace": "banc-modeles",
                         "labels": {"app": "banc-modeles", "banc/mode": mode}},
            "spec": {"backoffLimit": 0, "activeDeadlineSeconds": minutes * 60, "ttlSecondsAfterFinished": 172800,
                     "template": {"metadata": {"labels": {"app": "banc-modeles"}, "annotations": download_limit()},
                                  "spec": pod}}}


class Busy(RuntimeError):
    """decision-ctl would not empty the node (code 3: a guest Ludo started
    by hand runs there): it is left alone tonight."""


def named(output, label):
    """The names after « label: » in decision-ctl's answer."""
    line = next((l for l in output.splitlines() if l.startswith(label + ":")), ":")
    return line.split(":", 1)[1].split()


def ssh(target, command, run, timeout, port=22):
    return run(["ssh", "-i", "/etc/banc-ssh/id_ed25519", "-p", str(port), "-o", "BatchMode=yes",
                "-o", "UserKnownHostsFile=/etc/banc-hotes/known_hosts", "-o", "StrictHostKeyChecking=yes",
                "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30", target, *command],
               capture_output=True, text=True, timeout=timeout)


def prepare(target, log, run=subprocess.run):
    """Empties the node (decision-ctl « preparer »): up to three live moves,
    a few minutes each. Returns the guests that stayed, and those that left."""
    p = ssh(target, ["preparer"], run, 2400)
    log(f"decision, {target} preparer (code {p.returncode}): {p.stdout.strip()} {p.stderr.strip()}")
    if p.returncode == 3:
        raise Busy("l'hôte n'a pas été vidé : une VM y roule à la demande de Ludo")
    if p.returncode != 0:
        raise RuntimeError(f"ssh {target} preparer : code {p.returncode}")
    return named(p.stdout, "domaines"), named(p.stdout, "deplaces")


def bring_back(moved, peers, log, run=subprocess.run):
    """Moves back to the node the guests « preparer » moved off it. A move runs
    on the host that holds the guest: each peer is asked in turn (nixos-iac
    modules/decision-retour.nix; code 4 = not here). Returns those not back."""
    left = []
    for vm in moved:
        for peer in peers:
            try:
                p = ssh(peer, ["ramener", vm], run, 2400)
            except (OSError, subprocess.SubprocessError) as e:
                log(f"decision, {peer} ramener {vm}: {e!r}")
                continue
            log(f"decision, {peer} ramener {vm} (code {p.returncode}): {p.stdout.strip()} {p.stderr.strip()}")
            if p.returncode != 4:
                break
        else:
            p = None
        if p is None or p.returncode != 0:
            left.append(vm)
    return left


DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
DAY_MARK = "DECISION-JOUR "


def fetch_daily(v, cat, run=subprocess.run):
    """Asks the console for the newest set of the day and puts it in the
    bucket under its day, unless that day's file is already there (a set is
    asked once; one put by hand wins). Returns the day, or None when the
    console has nothing. Raises when it cannot be asked or answers something
    else than a set: a producer that broke must not look like a quiet day."""
    rules = cat["veille"]["jour"]
    where = rules["ssh"]
    p = ssh(where["cible"], [], run, 120, where.get("port", 22))
    marked = [l for l in p.stdout.splitlines() if l.startswith(DAY_MARK)]
    if p.returncode != 0 or len(marked) != 1:
        raise RuntimeError(f"ssh {where['cible']} : code {p.returncode}, {len(marked)} ligne(s) {DAY_MARK.strip()} {p.stderr.strip()[:200]}".rstrip())
    day = json.loads(marked[0][len(DAY_MARK):])
    if not isinstance(day, dict) or not isinstance(day.get("cas"), list):
        raise RuntimeError("le jeu du jour n'est pas un objet avec ses « cas »")
    date = day.get("date")
    if not day["cas"] or date is None:
        v.log("decision, set of the day: the console has none")
        return None
    if not isinstance(date, str) or not DAY.match(date):
        raise RuntimeError(f"date du jeu refusée : {str(date)[:40]!r}")
    name = f"{rules['prefixe']}{date}.json"
    if v.s3_read(name, None) is None:
        v.s3_write(name, {"source": str(day.get("source", ""))[:80], "cas": day["cas"]})
        v.log(f"decision, set of {date}: {len(day['cas'])} case(s) from the console, now in the bucket")
    return date


def daily_cases(cat, raw):
    """The cases of a set of the day that the catalogue can ask: a copy of
    each use (its question, its criteria) with the day's cases in place of
    its own. A case of an unknown use, without a text, too long, or whose
    answer the question does not allow is dropped; the count is cut at
    « max_cas ». Returns (uses, dropped)."""
    rules, uses, kept, dropped = cat["veille"]["jour"], {u["id"]: u for u in cat["questions"]["usages"]}, {}, 0
    cases = raw.get("cas") if isinstance(raw, dict) else None
    for case in cases if isinstance(cases, list) else []:
        use = uses.get(case.get("usage")) if isinstance(case, dict) else None
        text, expected = (case.get("etat"), case.get("attendu")) if use else (None, None)
        allowed = isinstance(expected, bool) if use and use["type"] == "noul" else use and expected in (use.get("criteria") or {})
        if (not use or not isinstance(text, str) or not text.strip() or len(text) > rules["etat_max"] or not allowed
                or sum(len(c) for c in kept.values()) >= rules["max_cas"]):
            dropped += 1
            continue
        kept.setdefault(use["id"], []).append({"etat": text, "attendu": expected})
    return [dict(uses[name], cas=kept[name]) for name in uses if name in kept], dropped


def daily_set(v, cat, state):
    """The newest set of the day the bucket holds, at most « age_max_jours »
    old: {date, source, usages, cas} or None. A set with fewer than
    « min_cas » good cases says nothing and is left alone. One whose every
    model is done is still returned: daily_models says what is left."""
    rules = cat["veille"]["jour"]
    for back in range(rules["age_max_jours"] + 1):
        date = (v.NOW - dt.timedelta(days=back)).strftime("%Y-%m-%d")
        raw = v.s3_read(f"{rules['prefixe']}{date}.json", None)
        if raw is None:
            continue
        uses, dropped = daily_cases(cat, raw)
        count = sum(len(u["cas"]) for u in uses)
        if dropped:
            v.log(f"decision, set of {date}: {dropped} case(s) dropped (unknown use, answer the question does not allow, too long, or past the cap)")
        if count < rules["min_cas"]:
            v.log(f"decision, set of {date}: {count} good case(s), fewer than {rules['min_cas']}: not asked")
            return None
        return {"date": date, "source": str(raw.get("source", ""))[:80], "usages": uses, "cas": count}
    return None


def daily_models(cat, state, version, day):
    """The catalogue's models the set of the day is still owed to: those
    these cards measured whole on the fixed cases (a model that does not fit
    is not asked every night), less those already asked this set."""
    on_card, done = cat["veille"]["carte"], state.get("jour", {}).get(day["date"], {})
    nodes = on_card["noeuds"] + on_card.get("noeuds_avant", [])
    measured = state.get("mesures", {})
    return [m for m in cat["modeles"]
            if (measured.get(key(m, version, cat)) or {}).get("carte") == "ok"
            and measured[key(m, version, cat)].get("carte_noeud") in nodes and m["id"] not in done]


def wait_for_cards(v, speech, minutes):
    """True once the speech bench does not hold the cards; False if it still
    does after `minutes`."""
    for minute in range(minutes + 1):
        other = veille_voix.holder(v, speech, "decision")
        if not other:
            return True
        if minute < minutes:
            v.log(f"decision: the cards are held by the {other} bench, waiting")
            time.sleep(60)
    return False


def card_jobs(v, models, nodes, job):
    """Runs job(model, node) for every model, one at a time on each node, and
    yields (model, node, result) in the order given. A Job that blows up
    stops what has not started."""
    free = queue.Queue()
    for node in nodes:
        free.put(node)

    stop = threading.Event()

    def one(m):
        node = free.get()
        try:
            if stop.is_set():
                raise RuntimeError("stopped: an earlier card Job blew up")
            return node, job(m, node)
        except BaseException:
            stop.set()
            raise
        finally:
            free.put(node)

    with ThreadPoolExecutor(max_workers=len(nodes)) as pool:
        futures = [(m, pool.submit(one, m)) for m in models]
        try:
            for m, future in futures:
                node, result = future.result()
                yield m, node, result
        finally:
            for _, future in futures:
                future.cancel()


def card_words(c):
    """The card's half of a line; nothing when the card was not asked."""
    if not c:
        return ""
    if c.get("statut") != "ok":
        return f" ; carte : {c.get('statut')} {str(c.get('erreur', ''))[:60]}".rstrip()
    all_ = c["usages"]["tout"]
    return f" ; carte : {all_['justes']} justes, {all_['ms_median']} ms"


def line(r):
    """One result, the way it is read on a phone."""
    if r.get("statut") != "ok":
        return f"{r['modele']} : {r.get('statut')} {str(r.get('erreur', ''))[:90]}".rstrip() + card_words(r.get("carte"))
    if "usages" not in r:                                         # a card Job whose CPU row is gone
        return f"{r['modele']} :{card_words(r.get('carte'))[2:]}"
    all_ = r["usages"]["tout"]
    seconds = f"{all_['ms_median'] / 1000:.1f}".replace(".", ",")  # not the dot of « kev-0.8b »
    return f"{r['modele']} : {all_['justes']} justes sur {all_['cas']}, {seconds} s par décision" + card_words(r.get("carte"))


def run(v):
    """One run of the watch; returns the results of the Jobs it ran.
    v is the veille module: its log, its S3, its Kubernetes client."""
    cat = catalogue()
    watch = cat["veille"]
    speech = veille_voix.catalogue()["veille"]
    state = v.s3_read(STATE, {})
    # The engine the chat bench settled on: one place decides the version.
    version = ((v.s3_read("etat.json", {}).get("moteurs") or {}).get("llamacpp") or {}).get("version")
    if not version or not v.image_exists(watch["image"].format(version=version)):
        v.log(f"decision: no image for llama.cpp {version}: nothing to do")
        return []
    try:
        found = discoveries(cat, state, v.get_json, v.NOW)
    except Exception as e:  # Hugging Face down: the catalogue is still measured
        v.log(f"decision: discovery failed: {e!r}")
        found = []
    todo = plan(cat, state, found, version)
    # The card's image comes out apart from the CPU's, sometimes later: a
    # night without it measures the CPU, and the cards catch up afterwards.
    on_card = watch.get("carte")
    if on_card and not v.image_exists(on_card["image"].format(version=version)):
        v.log(f"decision: no CUDA image for llama.cpp {version}: no card measurement tonight")
        on_card = None
    for m in todo:
        v.log(f"decision, planned: {m['id']} ({m['source']}, llama.cpp {version})")
    for m in (card_owed(cat, state, version) if on_card else []):
        v.log(f"decision, owed its card Job: {m['id']} ({m['source']}, llama.cpp {version})")
    trouble = []
    if on_card and (watch.get("jour") or {}).get("ssh") and not v.PLAN_ONLY:
        try:
            fetch_daily(v, cat)
        except Exception as e:           # red, and the bench goes on with what the bucket holds
            v.log(f"decision, set of the day: not fetched: {e!r}")
            trouble = [{"modele": "jeu du jour", "statut": "echec", "erreur": f"non récupéré : {e}"[:300]}]
    day = daily_set(v, cat, state) if on_card and watch.get("jour") else None
    if day:
        v.log(f"decision, set of {day['date']} ({day['cas']} cases, {day['source'] or 'no source named'}): "
              f"owed to {', '.join(m['id'] for m in daily_models(cat, state, version, day)) or 'nobody'}")
    if v.PLAN_ONLY:
        return []
    if state.get("pause") and not veille_voix.holder(v, speech, "decision"):
        veille_voix.resume(v, speech, state, STATE)     # a run that died while the speech models were paused
    if not todo and not (on_card and card_owed(cat, state, version)) and not (day and daily_models(cat, state, version, day)):
        v.log(f"decision: nothing new: {watch['noeud']} and the cards are not touched")
        return trouble
    nas = bool(archive()) and v.nas_answers()
    index, results = v.s3_read("decision-index.json", []), list(trouble)
    nothing = {"statut": "echec", "erreur": "aucun résultat dans le journal"}
    if todo:
        results += cpu_phase(v, cat, version, todo, state, index, nas, nothing)
    asked = []
    if on_card:
        owed = card_owed(cat, state, version)[:watch["par_nuit"]]
        # Before the pause: is there anything for the cards at all? The fixed
        # cases first; the set of the day is asked of what they left measured.
        if owed or (day and daily_models(cat, state, version, day)):
            nodes = veille_voix.free_nodes(v, on_card["noeuds"])
            if not nodes:
                v.log("decision: someone plays on every card node: the card Jobs wait for another night")
            elif not wait_for_cards(v, speech, on_card["attente_minutes"]):
                v.log("decision: the cards are still held by the speech bench: the card Jobs wait for another night")
            else:
                with cards(v, speech, state):
                    if owed:
                        card_phase(v, cat, version, owed, state, index, results, nas, nothing, nodes)
                    if day:
                        asked = daily_phase(v, cat, version, day, state, nas, nothing, nodes)
    if results:
        count = len([r for r in results if "source" in r])        # not luna's row, nor the set's
        v.notify(f"Banc de décision : {count} modèle{'s' if count > 1 else ''}",
                 "\n".join(line(r) for r in results))
    if asked:
        v.notify(f"Banc de décision, jeu du {day['date']} : {day['cas']} cas", "\n".join(daily_line(r) for r in asked))
    return results + asked


def cpu_phase(v, cat, version, todo, state, index, nas, nothing):
    """The CPU Jobs, on the node emptied for them; its guests come back
    before the cards are asked. Returns the rows, and what is red."""
    watch, results = cat["veille"], []
    try:
        stayed, moved = prepare(watch["ssh"], v.log)
    except Exception as e:
        v.log(f"decision: {watch['noeud']} not prepared: {e!r}")
        return [{"modele": watch["noeud"], "statut": "echec", "erreur": f"préparation : {e}"}]
    try:
        for m in todo:
            r = v.run_job_raw(manifest(m, version, cat, v.NOW, nas), "DECISION-RESULTAT ") or {
                "modele": m["id"], "source": m["source"], **nothing}
            # Its model and source the way the catalogue writes them: the card's Job finds the row by them.
            r.update(modele=m["id"], source=m["source"], date=v.NOW.isoformat(timespec="seconds"), version=version,
                     noeud=watch["noeud"], questions=cat["questions"]["version"], voisins=stayed)
            v.log(f"decision: {line(r)}")
            state.setdefault("mesures", {})[key(m, version, cat)] = {"date": r["date"], "statut": r.get("statut")}
            if m.get("decouvert"):
                r["decouvert"] = True
                state.setdefault("decouverts", {})[m["decouvert"]] = r["date"]
            index.append(r)
            results.append(r)
            v.s3_write("decision-index.json", index)
            v.s3_write(STATE, state)
    finally:
        # Whatever happened above, the guests go home: luna is theirs by day.
        left = bring_back(moved, watch["retour"], v.log) if moved else []
        v.log(f"decision: moved off {watch['noeud']}: {moved or 'nothing'}; not back: {left or 'none'}")
    if left:
        results.append({"modele": watch["noeud"], "statut": "echec",
                        "erreur": f"retour : {', '.join(left)} pas revenu sur {watch['noeud']}"})
    return results


@contextlib.contextmanager
def cards(v, speech, state):
    """The two speech cards are the bench's inside: the lease is taken, the
    house's speech models are paused, and both are undone whatever happens."""
    veille_voix.take(v, "decision")
    try:
        veille_voix.pause(v, speech, state, STATE)
        yield
    finally:
        try:
            veille_voix.resume(v, speech, state, STATE)
        finally:
            veille_voix.release(v)


def evicted(v, node, result):
    """A card Job that gave no good result on a node where someone plays now:
    game mode evicted it (the speech nodes are the arcades). That says nothing
    about the model: not written down, owed again another night."""
    if (result or {}).get("statut") == "ok" or not veille_voix.in_game(v, node):
        return False
    v.log(f"decision: a game started on {node}: its card Job is not counted")
    return True


def card_phase(v, cat, version, owed, state, index, results, nas, nothing, nodes):
    """The card Jobs of the fixed cases, on the speech nodes' cards nobody
    plays on (`nodes`). The card's figures go on the row the CPU wrote: one
    row a model, an engine and a set of questions. Adds to `results` the rows
    that were not there."""
    job = lambda m, node: v.run_job_raw(manifest(m, version, cat, v.NOW, nas, card=node), "DECISION-RESULTAT ")
    for m, node, c in card_jobs(v, owed, nodes, job):
        if evicted(v, node, c):
            continue
        c = c or dict(nothing)
        c.update(date=v.NOW.isoformat(timespec="seconds"), noeud=node)
        row = next((x for x in reversed(index) if (x.get("modele"), x.get("source"), x.get("version"), x.get("questions"))
                    == (m["id"], m["source"], version, cat["questions"]["version"])), None)
        if row is None:                           # a discovery whose row is gone: the state alone remembered it
            row = {"modele": m["id"], "source": m["source"], "statut": "ok", "version": version,
                   "noeud": cat["veille"]["noeud"], "questions": cat["questions"]["version"]}
            index.append(row)
        row["carte"] = c
        v.log(f"decision: {line(row)}")
        state["mesures"][key(m, version, cat)].update(carte=c.get("statut"), carte_noeud=node)
        if not any(r is row for r in results):
            results.append(row)
        v.s3_write("decision-index.json", index)
        v.s3_write(STATE, state)


def daily_line(r):
    """One model on the set of the day, the way it is read on a phone."""
    if r.get("statut") != "ok":
        return f"{r['modele']} : {r.get('statut')} {str(r.get('erreur', ''))[:90]}".rstrip()
    all_ = r["usages"]["tout"]
    return f"{r['modele']} : {all_['justes']} justes sur {all_['cas']}, {all_['ms_median']} ms"


def daily_phase(v, cat, version, day, state, nas, nothing, nodes):
    """The set of the day, asked of every model it is owed to, on the cards
    the watch already holds. One row a model and a day in
    decision-jour-index.json, apart from the fixed cases' index; the state
    remembers who was asked, so a run that dies asks only the rest."""
    models = daily_models(cat, state, version, day)
    if not models:
        return []
    index, rows = v.s3_read("decision-jour-index.json", []), []
    job = lambda m, node: v.run_job_raw(manifest(m, version, cat, v.NOW, nas, card=node, day=day), "DECISION-RESULTAT ")
    for m, node, r in card_jobs(v, models, nodes, job):
        if evicted(v, node, r):
            continue
        r = r or dict(nothing)
        r.update(modele=m["id"], source=m["source"], jour=day["date"], jeu=day["source"], version=version, noeud=node,
                 date=v.NOW.isoformat(timespec="seconds"))
        v.log(f"decision, set of {day['date']}: {daily_line(r)}")
        days = state.setdefault("jour", {})
        days.setdefault(day["date"], {})[m["id"]] = r.get("statut")
        for old in sorted(days)[:-cat["veille"]["jour"]["memoire_jours"]]:
            del days[old]
        index.append(r)
        rows.append(r)
        v.s3_write("decision-jour-index.json", index)
        v.s3_write(STATE, state)
    return rows


def card_failed(r):
    """« carte » is the card Job's result, or, in a row of the set of the day,
    the card's name."""
    return isinstance(r.get("carte"), dict) and r["carte"].get("statut") == "echec"


def failed(results):
    """Red in Cronicle: a model of the catalogue that gave no measurement, a
    kept model the NAS did not take, a card measurement that failed (one that
    does not fit is a result), a node that could not be prepared, or a
    guest that did not come back. Cards the speech bench held all night
    are not: the card Jobs stay owed. A Job of the set of the day that
    fails is red too, and so is a console that could not be asked for the
    set; a day without a set is not. A
    model found on Hugging Face that does not load is a result."""
    return [r["modele"] for r in results
            if (r.get("statut") == "echec" or r.get("archive_erreur") or card_failed(r)) and not r.get("decouvert")]


if __name__ == "__main__":
    import sys
    import veille
    bad = failed(run(veille))
    if bad:
        veille.log(f"decision: no measurement for {', '.join(bad)}")
    sys.exit(1 if bad else 0)
