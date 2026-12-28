"""The speech bench's own watch (CronJob banc-voix).

Started by Cronicle (« Banc d'essai de la voix »), on its own schedule: it
shares nothing with the chat bench but the bucket, the NAS and the helpers of
veille.py. It can run while the chat bench does, and by day.

Measures, on stella, the speech-to-text models nobody has measured yet: those
of stt-catalogue.json first, then what is new on Hugging Face. One Job per
model (voix-job.json, stt.py inside). The house's speech models step aside for
the measurements (« pause » below), and the decision models' bench borrows
that pause and the same two cards (veille_decision.py): a lease in the bucket
(cartes-voix.json) keeps the two from measuring at once.

The models and the clips are kept on the NAS and taken from there first, and
the node's cache cleans itself (voix_cache.py).

State in the bench's bucket: voix-etat.json (what was tried) and
voix-index.json (every result).

The public file (BANC_VOIX_PUBLIC_R2, read by labodeludo.dev/banc/voix/) is
rebuilt from voix-index.json at the end of every run: an allowlist of fields,
and only the rows of the cards in `cartes_publiees`.

`python3 veille_voix.py` is a run of the watch; `--plan` tells what it would
measure, without writing or starting anything; `--publier` only rebuilds the
public file.
"""
import datetime as dt
import hashlib
import json
import os
import re
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = "".join(f"&expand[]={f}" for f in ("createdAt", "downloads", "tags", "sha", "safetensors", "library_name", "gated"))
LANGUAGE_TAG = re.compile(r"^[a-z]{2,3}$")
# Tags of two or three letters that are not languages.
NOT_A_LANGUAGE = {"asr", "ctc", "tdt", "stt", "tts", "mlx", "nemo", "fp8", "rnn", "art", "pdf"}


def catalogue():
    with open(os.path.join(HERE, "stt-catalogue.json")) as f:
        return json.load(f)


def key(model, set_name):
    return f"{model['id']}|{model['revision'][:12]}|{set_name}"


def discoveries(cat, state, get_json, now):
    """Recent speech-to-text models that transformers loads: tagged with a
    wanted language, or from a followed author and not tagged for other
    languages only."""
    d = cat["veille"]["decouverte"]
    known = {m["depot"] for m in cat["modeles"]} | set(state.get("decouverts", {}))
    excluded = [re.compile(x) for x in d["exclure"]]
    base = "https://huggingface.co/api/models?pipeline_tag=automatic-speech-recognition&limit=100" + FIELDS
    queries = [f"{base}&sort=downloads&direction=-1&filter={urllib.parse.quote(lang)}" for lang in d["langues"]]
    queries += [f"{base}&sort=createdAt&direction=-1&author={urllib.parse.quote(a)}" for a in d["auteurs"]]
    found = {}
    for url in queries:
        for m in get_json(url):
            created = dt.datetime.fromisoformat(m["createdAt"].replace("Z", "+00:00"))
            params = (m.get("safetensors") or {}).get("total") or 0
            tags = m.get("tags") or []
            languages = {t for t in tags if LANGUAGE_TAG.match(t)} - NOT_A_LANGUAGE
            if (m["id"] in known or m.get("library_name") != "transformers" or m.get("gated")
                    or any(x.search(m["id"]) for x in excluded)
                    or now - created > dt.timedelta(days=d["age_max_jours"])
                    or not d["params_min_millions"] * 1e6 <= params <= d["params_max_millions"] * 1e6
                    or m.get("downloads", 0) < d["telechargements_min"]
                    or (languages and not languages & set(d["langues"]))
                    or (not languages and m["id"].split("/")[0] not in d["auteurs"])):
                continue
            found[m["id"]] = {"id": "hf-" + m["id"].split("/")[-1].lower(), "depot": m["id"], "revision": m["sha"],
                              "adaptateur": "whisper" if "whisper" in tags else "pipeline", "decouvert": True,
                              "note": f"découvert sur Hugging Face, {params / 1e6:.0f} M de paramètres"}
    return [found[k] for k in sorted(found)]


def plan(cat, state, found):
    """What to measure tonight: the catalogue first, then the discoveries;
    never twice the same model, revision and set."""
    set_name, done, node = cat["veille"]["jeu"], state.get("mesures", {}), cat["veille"]["noeud"]

    def due(m):
        # « Does not fit » is the answer of one card: asked again on another.
        # Before the node was written down (2026-12-24), it was vega.
        before = done.get(key(m, set_name))
        return before is None or (before.get("statut") == "ne_rentre_pas" and before.get("noeud", "vega") != node)
    wanted = [m for m in cat["modeles"] + found if due(m)]
    return wanted[:cat["veille"]["par_nuit"]]


# --------------------------------------------------------------------------
# The card: the service that holds it steps aside for a measurement
# --------------------------------------------------------------------------

PAUSE_WAIT_S = 180
LEASE = "cartes-voix.json"


def holder(v, watch, me):
    """The other bench that holds the speech cards right now, or None. The
    speech bench and the decision models' (veille_decision.py) both take the
    two cards whole: the one that starts second must not measure beside the
    first, nor have its pause undone when the first puts the services back.
    A lease older than `bail_minutes` is a watch that died: nobody's."""
    lease = v.s3_read(LEASE, {})
    if lease.get("banc") in (None, me):
        return None
    age = dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(lease["date"])
    return lease["banc"] if age < dt.timedelta(minutes=watch.get("bail_minutes", 180)) else None


def take(v, me):
    v.s3_write(LEASE, {"banc": me, "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")})


def release(v):
    v.s3_write(LEASE, {})


def scale(v, target, replicas=None):
    """The replicas of the paused Deployment: read (and what is still running),
    or set. Its Scale subresource only: the watch can do nothing else there."""
    path = f"/apis/apps/v1/namespaces/{target['namespace']}/deployments/{target['deployment']}/scale"
    current = v.k8s("GET", path)
    if replicas is None:
        return current["spec"].get("replicas", 0), current.get("status", {}).get("replicas", 0)
    current["spec"]["replicas"] = replicas
    v.k8s("PUT", path, current)


GAME_TAINT = "jeu"


def in_game(v, node):
    """Someone plays on this node: the speech nodes are the arcades, and game
    mode taints one with jeu=actif:NoExecute (nixos-iac hosts/luna,
    arcade-ctl). A Job sent there would wait for the game to end, and one
    already there is evicted. A node that cannot be read is taken as free:
    the bench ran without this question before."""
    try:
        taints = v.k8s("GET", f"/api/v1/nodes/{node}")["spec"].get("taints") or []
    except Exception as e:
        v.log(f"speech: {node} could not be read ({e!r}): taken as free")
        return False
    return any(t.get("key") == GAME_TAINT for t in taints)


def free_nodes(v, nodes):
    """The nodes nobody plays on, in the order given."""
    return [n for n in nodes if not in_game(v, n)]


def holds_a_speech_card(v, watch, target):
    """A service with `si_pod` is paused only when one of its pods runs on a
    speech node, where it would hold the card. One without it is the house's
    speech: always paused (the voice may be on stella in relief, away from
    the bench's cards; it is stopped all the same and comes back on an
    arcade)."""
    if not target.get("si_pod"):
        return True
    pods = v.k8s("GET", f"/api/v1/namespaces/{target['namespace']}/pods"
                        f"?labelSelector={urllib.parse.quote(target['si_pod'])}")["items"]
    return any(p["spec"].get("nodeName") in watch["noeuds_permis"] for p in pods)


def pause(v, watch, state, state_key="voix-etat.json"):
    """Frees the cards before the measurements: every service of `pause` (the
    house's speech models on the speech nodes) goes to zero. Written to the
    state first, service by service, so that a watch that dies leaves a note
    the next run acts on. An error here stops the run: measuring next to one
    of them would say « does not fit » wrongly. `state` and `state_key`: the
    state of the bench that pauses, and where it lives in the bucket."""
    note = {}
    for target in watch.get("pause") or []:
        name = f"{target['namespace']}/{target['deployment']}"
        if not holds_a_speech_card(v, watch, target):
            continue                     # elsewhere: nothing of ours to free
        wanted, _ = scale(v, target)
        if not wanted:
            continue                     # already stopped by someone: not ours to restart
        note[name] = wanted
        state["pause"] = {"services": dict(note), "date": v.NOW.isoformat(timespec="seconds")}
        v.s3_write(state_key, state)
        scale(v, target, 0)
    deadline = time.monotonic() + PAUSE_WAIT_S
    for target in watch.get("pause") or []:
        name = f"{target['namespace']}/{target['deployment']}"
        while name in note and scale(v, target)[1]:
            if time.monotonic() > deadline:
                resume(v, watch, state, state_key)
                raise RuntimeError(f"{name} still running after {PAUSE_WAIT_S} s")
            time.sleep(5)
    if note:
        v.log(f"speech cards: {', '.join(note)} paused for the measurements")
    return note


def resume(v, watch, state, state_key="voix-etat.json"):
    """Puts the paused services back, from the note in the state: after the
    measurements, and at the start of a run when the one before died. A note
    from before 2026-12-25 names no service: it was voix/stt."""
    note = state.get("pause")
    if not note:
        return
    services = note.get("services") or {"voix/stt": note["replicas"]}
    for name, replicas in services.items():
        namespace, deployment = name.split("/")
        scale(v, {"namespace": namespace, "deployment": deployment}, replicas)
        v.log(f"speech cards: {name} back to {replicas}")
    del state["pause"]
    v.s3_write(state_key, state)


def archive():
    """Where the NAS copy lives: the chat bench's own archive (catalogue.json)."""
    with open(os.path.join(HERE, "catalogue.json")) as f:
        return json.load(f)["cache"].get("archive")


def download_limit():
    """The chat bench's cap on a pod's downloads (veille.download_limit)."""
    with open(os.path.join(HERE, "catalogue.json")) as f:
        top = json.load(f)["cache"].get("debit_max")
    return {"kubernetes.io/ingress-bandwidth": top} if top else {}


def manifest(model, set_name, node, now, nas=False, script="stt", mode=""):
    """The Job of one run. `nas`: mount the archive; only when the NAS
    answers, a pod whose NFS server is down never starts.
    Refuses a node the speech bench may not use (noeuds_permis)."""
    allowed = catalogue()["veille"]["noeuds_permis"]
    if node not in allowed:
        raise ValueError(f"speech bench: node {node!r} is not allowed, only {', '.join(allowed)}")
    with open(os.path.join(HERE, "voix-job.json")) as f:
        text = f.read()
    digest = hashlib.sha1(f"{script}|{mode}|{key(model, set_name)}|{now.isoformat()}".encode()).hexdigest()[:8]
    for mark, value in {"@ID@": f"{now:%m%d}-{digest}", "@SCRIPT@": script, "@MODELE@": model["id"], "@JEU@": set_name,
                        "@NOEUD@": node, "@CARTES@": "void" if mode == "menage" else "all"}.items():
        text = text.replace(mark, value)
    job = json.loads(text)
    job["spec"]["template"]["metadata"]["annotations"] = download_limit()
    spec = job["spec"]["template"]["spec"]
    env = spec["containers"][0]["env"]
    if model.get("decouvert"):
        # Not in the catalogue the Job mounts: the whole entry goes with it.
        next(e for e in env if e["name"] == "VOIX_MODELE")["value"] = json.dumps(model, ensure_ascii=False)
    if mode:
        env.append({"name": "VOIX_MODE", "value": mode})
    if nas and archive():
        spec["volumes"].append({"name": "archive", "nfs": {"server": archive()["serveur"], "path": archive()["chemin"]}})
        spec["containers"][0]["volumeMounts"].append({"name": "archive", "mountPath": "/archive"})
    return job


def line(r):
    """One result, the way it is read on a phone."""
    if r.get("statut") != "ok":
        return f"{r['modele']} : {r.get('statut')} ({str(r.get('erreur', ''))[:90]})"
    pct = lambda x: f"{x * 100:.1f}".replace(".", ",")
    return (f"{r['modele']} : {pct(r['wer'])} % d'erreur, {str(r['delai_median_s']).replace('.', ',')} s par phrase, "
            f"{r['vram_pic_mio'] / 1024:.1f} Go".replace(".", ","))


def run(v):
    """One run of the watch; returns the results of the Jobs it ran.
    v is the veille module: its log, its S3, its Kubernetes client."""
    cat = catalogue()
    state = v.s3_read("voix-etat.json", {})
    try:
        found = discoveries(cat, state, v.get_json, v.NOW)
    except Exception as e:  # Hugging Face down: the catalogue is still measured
        v.log(f"speech: discovery failed: {e!r}")
        found = []
    todo = plan(cat, state, found)
    for m in todo:
        v.log(f"speech, planned: {m['id']} ({m['depot']})")
    watch = cat["veille"]
    if v.PLAN_ONLY:
        return []
    other = holder(v, watch, "voix")
    if other:
        # Its measurements need the cards whole and the services down: this
        # run measures nothing and puts nothing back. The next one will.
        v.log(f"speech: the cards are held by the {other} bench: nothing tonight")
        return []
    resume(v, watch, state)              # a run that died while the service was paused
    # The same for the decision bench, which runs once a night: its dead run
    # would leave the house without its speech models until the next evening.
    theirs = v.s3_read("decision-etat.json", {})
    resume(v, watch, theirs, "decision-etat.json")
    # The node named first, or another speech node when someone plays on it.
    free = free_nodes(v, [watch["noeud"]] + [n for n in watch["noeuds_permis"] if n != watch["noeud"]])
    if not free:
        v.log("speech: someone plays on every speech node: nothing tonight")
        return []
    node = free[0]
    nas = bool(archive()) and v.nas_answers()
    if not todo:
        # Every run cleans the node's cache; on quiet weeks, a run for that alone.
        last = state.get("menage", "")
        if not last or v.NOW - dt.datetime.fromisoformat(last) > dt.timedelta(days=watch["menage_jours"]):
            r = v.run_job_raw(manifest({"id": "menage", "revision": ""}, "", node, v.NOW, nas, mode="menage"),
                              "STT-RESULTAT ") or {}
            v.log(f"speech, cleanup: {json.dumps(r, ensure_ascii=False)}")
            if r.get("statut") == "ok":
                state["menage"] = v.NOW.isoformat(timespec="seconds")
                v.s3_write("voix-etat.json", state)
        else:
            v.log("speech: nothing new")
        return []
    index, results = v.s3_read("voix-index.json", []), []
    take(v, "voix")
    try:
        pause(v, watch, state)
        for m in todo:
            job = manifest(m, watch["jeu"], node, v.NOW, nas)
            r = v.run_job_raw(job, "STT-RESULTAT ") or {"modele": m["id"], "depot": m["depot"], "jeu": watch["jeu"],
                                                         "statut": "echec", "erreur": "aucun résultat dans le journal"}
            if r.get("statut") != "ok" and in_game(v, node):
                # A game started meanwhile and evicted the Job: that says
                # nothing about the model. Not written down, asked again.
                v.log(f"speech: {m['id']} not measured, a game started on {node}: the rest waits for another night")
                break
            r["date"], r["noeud"] = v.NOW.isoformat(timespec="seconds"), node
            v.log(f"speech: {line(r)}")
            state.setdefault("mesures", {})[key(m, watch["jeu"])] = {"date": r["date"], "statut": r.get("statut"),
                                                                    "noeud": node}
            state["menage"] = r["date"]
            if m.get("decouvert"):
                r["decouvert"] = True
                state.setdefault("decouverts", {})[m["depot"]] = r["date"]
            index.append(r)
            results.append(r)
            v.s3_write("voix-index.json", index)
            v.s3_write("voix-etat.json", state)
    finally:
        try:
            resume(v, watch, state)
        finally:
            release(v)
    if results:
        v.notify(f"Banc de transcription : {len(results)} modèle{'s' if len(results) > 1 else ''}",
                 "\n".join(line(r) for r in results))
    return results


# --------------------------------------------------------------------------
# The public file: what labodeludo.dev/banc/voix/ reads
# --------------------------------------------------------------------------

NAME_OK = re.compile(r"^[a-z0-9][a-z0-9._-]{0,80}$")
REPO_OK = re.compile(r"^[A-Za-z0-9][\w.-]{0,60}/[A-Za-z0-9][\w.-]{0,90}$")
# « echec » stays out: a model that did not load says nothing about the model.
PUBLIC_STATUSES = {"ok", "ne_rentre_pas", "non_supporte"}
PUBLIC_NUMBERS = ("clips", "wer", "cer", "exactes", "delai_median_s", "delai_p90_s", "temps_reel",
                  "chargement_s", "vram_pic_mio")


def card_label(name):
    """nvidia-smi's name, the way the site writes a card."""
    return re.sub(r"^NVIDIA (GeForce )?| GPU$", "", str(name or "")).strip()


def public_row(r, cat):
    """One voix-index.json row → one public row, or None. Allowlist of fields,
    every value checked: no error text, no node name, no transcript. Only the
    nodes that hold or held the speech bench's cards (noeuds_publies, or
    noeuds_permis without it) and those cards (cartes_publiees); a row
    without its card is not published. A row without
    its node is from before the node was written down (2026-12-24): vega."""
    watch = cat["veille"]
    model, card = str(r.get("modele", "")).removeprefix("hf-"), card_label(r.get("carte"))
    total = r.get("carte_mio")
    if (not NAME_OK.match(model) or not REPO_OK.match(str(r.get("depot", "")))
            or r.get("statut") not in PUBLIC_STATUSES or r.get("jeu") not in cat["jeux"]
            or (r.get("noeud") or "vega") not in watch.get("noeuds_publies", watch["noeuds_permis"])
            or card not in watch["cartes_publiees"]
            or not isinstance(total, int) or isinstance(total, bool) or not 1024 <= total < 1e6
            or not re.match(r"^\d{4}-\d{2}-\d{2}", str(r.get("date", "")))):
        return None
    out = {"date": r["date"][:10], "modele": model, "depot": r["depot"], "jeu": r["jeu"],
           "carte": card, "carte_go": round(total / 1024), "statut": r["statut"]}
    if r["statut"] == "ok":
        for k in PUBLIC_NUMBERS:
            v = r.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v < 1e7:
                out[k] = v
        if not {"clips", "wer", "delai_median_s"} <= set(out):
            return None
    return out


def public_file(index, cat, generated):
    """The latest row of each model, set and card."""
    latest = {}
    for r in sorted((x for x in (public_row(r, cat) for r in index) if x), key=lambda x: x["date"]):
        latest[(r["modele"], r["jeu"], r["carte"], r["carte_go"])] = r
    return {"schema": 1, "genere": generated, "jeux": sorted({r["jeu"] for r in latest.values()}),
            "mesures": sorted(latest.values(), key=lambda x: (x["modele"], x["carte_go"]))}


def publish(v, index, cat):
    """Writes the public file to R2, then reads it back like a visitor.
    Returns False if either fails (red in Cronicle). Without
    BANC_VOIX_PUBLIC_R2, does nothing and returns True."""
    target, url = os.environ.get("BANC_VOIX_PUBLIC_R2"), os.environ.get("BANC_VOIX_PUBLIC_URL")
    if not target or v.PLAN_ONLY:
        return True
    generated = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    public = public_file(index, cat, generated)
    if not v.upload_r2(json.dumps(public, ensure_ascii=False), target):
        return False
    if url:
        try:
            served = v.get_json(f"{url}?v={int(dt.datetime.now().timestamp())}").get("genere")
        except (OSError, ValueError) as e:
            served = f"unreadable ({e})"
        if served != generated:
            v.log(f"speech, public file: sent {generated}, the site serves {served}")
            return False
    v.log(f"speech, public file: {len(public['mesures'])} rows out of {len(index)}, {generated}")
    return True


def failed(results):
    """Red in Cronicle: a model of the catalogue that gave no measurement.
    A model found on Hugging Face that does not load is a result."""
    return [r["modele"] for r in results if r.get("statut") == "echec" and not r.get("decouvert")]


if __name__ == "__main__":
    # By hand: python3 veille_voix.py stt|tts <model id> [set] [menage] | kubectl create -f -
    # The Job the watch would create, NAS included (so: only while the NAS is up).
    import sys
    if not [a for a in sys.argv[1:] if not a.startswith("--")]:
        import veille
        # --publier: only rebuilds the public file from voix-index.json.
        bad = [] if veille.PUBLISH_ONLY else failed(run(veille))
        if bad:
            veille.log(f"speech: no measurement for {', '.join(bad)}")
        published = publish(veille, veille.s3_read("voix-index.json", []), catalogue())
        if not published:
            veille.log("speech: public file NOT published")
        sys.exit(1 if bad or not published else 0)
    script, model_id, *rest = sys.argv[1:]
    with open(os.path.join(HERE, f"{script}-catalogue.json")) as f:
        models = {m["id"]: m for m in json.load(f)["modeles"]}
    watch = catalogue()["veille"]
    model = models.get(model_id) or {"id": model_id, "revision": ""}
    print(json.dumps(manifest(dict(model, revision=model.get("revision", "")), rest[0] if rest else watch["jeu"],
                              watch["noeud"], dt.datetime.now(dt.timezone.utc), nas=True, script=script,
                              mode=rest[1] if len(rest) > 1 else "")))
