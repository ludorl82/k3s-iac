"""The decision models' own watch (CronJob banc-decision).

Started by Cronicle (« Banc d'essai des modèles de décision »), at night. It
shares the bucket, the NAS and the helpers of veille.py with the chat bench,
and nothing else: it does not touch bob, so it may run while the chat bench
holds bob's cards.

Measures the decision models nobody has measured yet with the current
llama.cpp and the current questions: those of decision-catalogue.json first,
then one found on Hugging Face. Two Jobs per model (decision.py inside), in
two phases:

1. The CPU's, on luna. Before the first one, luna is emptied (nixos-iac
   hosts/luna, decision-ctl « preparer »): the arcades are shut down and
   every other guest moves to stella or vega, so a 30 GB model has the RAM
   and the times mean something. After the last one the guests that were
   moved come back to luna (nixos-iac modules/decision-retour.nix,
   « ramener » on stella and vega); the arcades stay off, they start on
   demand. No new model = luna is not touched.
2. The card's, on the RTX 3050 8 GB of stella and vega (« carte » in the
   catalogue), one model per node at a time. Those cards hold the house's
   speech models: they are scaled to zero for the measurements and put back
   after, with the speech bench's own pause (veille_voix.py, « pause » in
   stt-catalogue.json), so the card is the model's alone. A lease in the
   bucket keeps this bench and the speech bench from holding the cards at
   once: this one waits for the other, then gives up for the night. Every
   model whose CPU measurement is there and that these cards have not seen
   is owed its card Job: tonight's, those of a night without the CUDA
   image, and those measured on luna's card before 2026-12-27.

State in the bench's bucket: decision-etat.json (what was tried) and
decision-index.json (every result).

`python3 veille_decision.py` is a run of the watch; `--plan` tells what it
would measure, without writing, moving or starting anything.
"""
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
    without its node is luna's (before 2026-12-27): asked again here."""
    suffix = f"|{version}|q{cat['questions']['version']}"
    nodes = cat["veille"]["carte"]["noeuds"]
    owed = []
    for k, m in state.get("mesures", {}).items():
        if k.endswith(suffix) and m.get("statut") == "ok" and ("carte" not in m or m.get("carte_noeud") not in nodes):
            ident, source = k.split("|")[:2]
            owed.append({"id": ident, "source": source})
    return owed


def manifest(model, version, cat, now, nas=False, card=None):
    """The Job of one model. `nas`: mount the archive; only when the NAS
    answers, a pod whose NFS server is down never starts. `card`: the node
    whose card measures it (one of « carte.noeuds »); None is the CPU's Job."""
    watch, arch = cat["veille"], archive() or {}
    on_card = watch.get("carte") or {}
    if card and card not in on_card["noeuds"]:
        raise ValueError(f"decision bench: no card Job on {card!r}, only {', '.join(on_card['noeuds'])}")
    digest = hashlib.sha1(f"{key(model, version, cat)}|{card}|{now.isoformat()}".encode()).hexdigest()[:8]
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
    minutes = on_card.get("minutes", watch["minutes"]) if card else model.get("minutes", watch["minutes"])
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
    return {"apiVersion": "batch/v1", "kind": "Job",
            "metadata": {"name": f"decision-{now:%m%d}-{digest}", "namespace": "banc-modeles",
                         "labels": {"app": "banc-modeles", "banc/mode": "decision-carte" if card else "decision"}},
            "spec": {"backoffLimit": 0, "activeDeadlineSeconds": minutes * 60, "ttlSecondsAfterFinished": 172800,
                     "template": {"metadata": {"labels": {"app": "banc-modeles"}}, "spec": pod}}}


class Busy(RuntimeError):
    """An arcade would not stop: the node is left alone tonight."""


def named(output, label):
    """The names after « label: » in decision-ctl's answer."""
    line = next((l for l in output.splitlines() if l.startswith(label + ":")), ":")
    return line.split(":", 1)[1].split()


def ssh(target, command, run, timeout):
    return run(["ssh", "-i", "/etc/banc-ssh/id_ed25519", "-o", "BatchMode=yes",
                "-o", "UserKnownHostsFile=/etc/banc-hotes/known_hosts", "-o", "StrictHostKeyChecking=yes",
                "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30", target, *command],
               capture_output=True, text=True, timeout=timeout)


def prepare(target, log, run=subprocess.run):
    """Empties the node (decision-ctl « preparer »): up to three live moves,
    a few minutes each. Returns the guests that stayed, and those that left."""
    p = ssh(target, ["preparer"], run, 2400)
    log(f"decision, {target} preparer (code {p.returncode}): {p.stdout.strip()} {p.stderr.strip()}")
    if p.returncode == 3:
        raise Busy("une arcade ne s'est pas arrêtée")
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
    if v.PLAN_ONLY:
        return []
    if state.get("pause") and not veille_voix.holder(v, speech, "decision"):
        veille_voix.resume(v, speech, state, STATE)     # a run that died while the speech models were paused
    if not todo and not (on_card and card_owed(cat, state, version)):
        v.log(f"decision: nothing new: {watch['noeud']} and the cards are not touched")
        return []
    nas = bool(archive()) and v.nas_answers()
    index, results = v.s3_read("decision-index.json", []), []
    nothing = {"statut": "echec", "erreur": "aucun résultat dans le journal"}
    if todo:
        results += cpu_phase(v, cat, version, todo, state, index, nas, nothing)
    if on_card:
        owed = card_owed(cat, state, version)[:watch["par_nuit"]]
        if owed:
            card_phase(v, cat, speech, version, owed, state, index, results, nas, nothing)
    if results:
        count = len([r for r in results if r.get("modele") != watch["noeud"]])
        v.notify(f"Banc de décision : {count} modèle{'s' if count > 1 else ''}",
                 "\n".join(line(r) for r in results))
    return results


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


def card_phase(v, cat, speech, version, owed, state, index, results, nas, nothing):
    """The card Jobs, on the speech nodes' cards, the house's speech models
    paused meanwhile. The card's figures go on the row the CPU wrote: one row
    a model, an engine and a set of questions. Adds to `results` the rows
    that were not there."""
    on_card = cat["veille"]["carte"]
    if not wait_for_cards(v, speech, on_card["attente_minutes"]):
        v.log("decision: the cards are still held by the speech bench: the card Jobs wait for another night")
        return
    veille_voix.take(v, "decision")
    try:
        veille_voix.pause(v, speech, state, STATE)
        job = lambda m, node: v.run_job_raw(manifest(m, version, cat, v.NOW, nas, card=node), "DECISION-RESULTAT ")
        for m, node, c in card_jobs(v, owed, on_card["noeuds"], job):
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
    finally:
        try:
            veille_voix.resume(v, speech, state, STATE)
        finally:
            veille_voix.release(v)


def failed(results):
    """Red in Cronicle: a model of the catalogue that gave no measurement, a
    kept model the NAS did not take, a card measurement that failed (one that
    does not fit is a result), a node that could not be prepared, or a
    guest that did not come back. Cards the speech bench held all night
    are not: the card Jobs stay owed. A
    model found on Hugging Face that does not load is a result."""
    return [r["modele"] for r in results
            if (r.get("statut") == "echec" or r.get("archive_erreur") or (r.get("carte") or {}).get("statut") == "echec")
            and not r.get("decouvert")]


if __name__ == "__main__":
    import sys
    import veille
    bad = failed(run(veille))
    if bad:
        veille.log(f"decision: no measurement for {', '.join(bad)}")
    sys.exit(1 if bad else 0)
