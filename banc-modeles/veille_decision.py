"""The decision models' own watch (CronJob banc-decision).

Started by Cronicle (« Banc d'essai des modèles de décision »), at night. It
shares the bucket, the NAS and the helpers of veille.py with the chat bench,
and nothing else: it measures on luna, so it may run while the chat bench
holds bob's cards.

Measures the decision models nobody has measured yet with the current
llama.cpp and the current questions: those of decision-catalogue.json first,
then one found on Hugging Face. Two Jobs per model (decision.py inside): the
CPU's, then the card's (« carte » in the catalogue), which gives the time of
a decision on luna's card. That card is Frigate's and bge-m3's: they are not
paused, moved nor scaled, the Job only takes the memory they leave, and a
model that does not fit there whole is a result. A model measured before the
card was, or on a night without the CUDA image, gets its card Job alone.

Before the first Job, luna is emptied (nixos-iac hosts/luna, decision-ctl
« preparer »): the arcades are shut down and every other guest moves to
stella or vega, so a 30 GB model has the RAM and the times mean something.
Nothing new = luna is not touched. After the last Job the guests that were
moved come back to luna (nixos-iac modules/decision-retour.nix, « ramener »
on stella and vega); the arcades stay off, they start on demand.

State in the bench's bucket: decision-etat.json (what was tried) and
decision-index.json (every result).

`python3 veille_decision.py` is a run of the watch; `--plan` tells what it
would measure, without writing, moving or starting anything.
"""
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import urllib.parse

import banc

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
    questions, and that the card has not seen: the catalogue's, and the
    discovered ones, which only the state remembers."""
    suffix = f"|{version}|q{cat['questions']['version']}"
    owed = []
    for k, m in state.get("mesures", {}).items():
        if k.endswith(suffix) and m.get("statut") == "ok" and "carte" not in m:
            ident, source = k.split("|")[:2]
            owed.append({"id": ident, "source": source})
    return owed


def manifest(model, version, cat, now, nas=False, card=False, then_card=False):
    """The Job of one model. `nas`: mount the archive; only when the NAS
    answers, a pod whose NFS server is down never starts. `card`: the Job
    that measures on the node's card. `then_card`: a CPU Job the card's
    follows, so it leaves the files in the node's cache."""
    watch, arch = cat["veille"], archive() or {}
    on_card = watch.get("carte") or {}
    digest = hashlib.sha1(f"{key(model, version, cat)}|{card}|{now.isoformat()}".encode()).hexdigest()[:8]
    volumes = [{"name": "cache", "hostPath": {"path": watch["cache"], "type": "DirectoryOrCreate"}},
               {"name": "scripts", "configMap": {"name": "banc-scripts"}}]
    mounts = [{"name": "cache", "mountPath": "/cache"}, {"name": "scripts", "mountPath": "/banc", "readOnly": True}]
    if nas and arch:
        volumes.append({"name": "archive", "nfs": {"server": arch["serveur"], "path": arch["chemin"]}})
        mounts.append({"name": "archive", "mountPath": "/archive"})
    env = {"DECISION_MODELE": json.dumps(model, ensure_ascii=False), "DECISION_THREADS": str(watch["fils"]),
           "DECISION_MAX_GO": str(arch.get("max_go", 0))}
    if then_card and not card:
        env["DECISION_SUITE"] = "1"
    if card:
        # No nvidia.com/gpu request, like every pod on that card: it is
        # shared, and asking for it whole would wait for its tenants to leave.
        env.update(DECISION_CARTE="1", DECISION_CARTE_MARGE_GO=str(on_card["marge_go"]),
                   DECISION_CARTE_RESERVE_GO=str(on_card["reserve_go"]),
                   NVIDIA_VISIBLE_DEVICES="all", NVIDIA_DRIVER_CAPABILITIES="compute,utility")
    minutes = on_card.get("minutes", watch["minutes"]) if card else model.get("minutes", watch["minutes"])
    pod = {"nodeSelector": {"kubernetes.io/hostname": watch["noeud"]}, "restartPolicy": "Never",
           "automountServiceAccountToken": False, "volumes": volumes,
           "containers": [{"name": "decision", "image": (on_card if card else watch)["image"].format(version=version),
                           "command": ["python3", "-u", "/banc/decision.py"],
                           "env": [{"name": k, "value": v} for k, v in env.items()],
                           "volumeMounts": mounts,
                           # The node is the bench's for the night: its cores, no ceiling.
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
    state = v.s3_read("decision-etat.json", {})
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
    # night without it measures the CPU, and the card catches up afterwards.
    on_card = watch.get("carte")
    if on_card and not v.image_exists(on_card["image"].format(version=version)):
        v.log(f"decision: no CUDA image for llama.cpp {version}: no card measurement tonight")
        on_card = None
    owed = card_owed(cat, state, version)[:max(0, watch["par_nuit"] - len(todo))] if on_card else []
    for m in todo:
        v.log(f"decision, planned: {m['id']} ({m['source']}, llama.cpp {version})")
    for m in owed:
        v.log(f"decision, planned, card only: {m['id']} ({m['source']}, llama.cpp {version})")
    if v.PLAN_ONLY:
        return []
    if not todo and not owed:
        v.log(f"decision: nothing new: {watch['noeud']} is not touched")
        return []
    try:
        stayed, moved = prepare(watch["ssh"], v.log)
    except Exception as e:
        v.log(f"decision: {watch['noeud']} not prepared: {e!r}")
        return [{"modele": watch["noeud"], "statut": "echec", "erreur": f"préparation : {e}"}]
    nas = bool(archive()) and v.nas_answers()
    index, results = v.s3_read("decision-index.json", []), []
    nothing = {"statut": "echec", "erreur": "aucun résultat dans le journal"}

    def card_job(m):
        c = v.run_job_raw(manifest(m, version, cat, v.NOW, nas, card=True), "DECISION-RESULTAT ") or dict(nothing)
        c["date"] = v.NOW.isoformat(timespec="seconds")
        return c

    try:
        for m in todo:
            r = v.run_job_raw(manifest(m, version, cat, v.NOW, nas, then_card=bool(on_card)), "DECISION-RESULTAT ") or {
                "modele": m["id"], "source": m["source"], **nothing}
            r.update(date=v.NOW.isoformat(timespec="seconds"), version=version, noeud=watch["noeud"],
                     questions=cat["questions"]["version"], voisins=stayed)
            done = {"date": r["date"], "statut": r.get("statut")}
            if on_card:
                # Always, whatever the CPU said: this Job is also the one
                # that empties the node's cache.
                r["carte"] = card_job(m)
                done["carte"] = r["carte"].get("statut")
            v.log(f"decision: {line(r)}")
            state.setdefault("mesures", {})[key(m, version, cat)] = done
            if m.get("decouvert"):
                r["decouvert"] = True
                state.setdefault("decouverts", {})[m["decouvert"]] = r["date"]
            index.append(r)
            results.append(r)
            v.s3_write("decision-index.json", index)
            v.s3_write("decision-etat.json", state)
        for m in owed:
            # The card's figures go on the row the CPU wrote: one row a model,
            # an engine and a set of questions.
            row = next((x for x in reversed(index) if (x.get("modele"), x.get("source"), x.get("version"), x.get("questions"))
                        == (m["id"], m["source"], version, cat["questions"]["version"])), None)
            if row is None:
                row = {"modele": m["id"], "source": m["source"], "statut": "ok", "version": version,
                       "noeud": watch["noeud"], "questions": cat["questions"]["version"]}
                index.append(row)
            row["carte"] = card_job(m)
            row["carte"]["voisins"] = stayed
            v.log(f"decision: {line(row)}")
            state["mesures"][key(m, version, cat)]["carte"] = row["carte"].get("statut")
            results.append(row)
            v.s3_write("decision-index.json", index)
            v.s3_write("decision-etat.json", state)
    finally:
        # Whatever happened above, the guests go home: luna is theirs by day.
        left = bring_back(moved, watch["retour"], v.log) if moved else []
        v.log(f"decision: moved off {watch['noeud']}: {moved or 'nothing'}; not back: {left or 'none'}")
    if left:
        results.append({"modele": watch["noeud"], "statut": "echec",
                        "erreur": f"retour : {', '.join(left)} pas revenu sur {watch['noeud']}"})
    count = len(todo) + len(owed)
    v.notify(f"Banc de décision : {count} modèle{'s' if count > 1 else ''}",
             "\n".join(line(r) for r in results))
    return results


def failed(results):
    """Red in Cronicle: a model of the catalogue that gave no measurement, a
    kept model the NAS did not take, a card measurement that failed (one that
    does not fit is a result), a node that could not be prepared, or a
    guest that did not come back. A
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
