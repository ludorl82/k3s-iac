#!/usr/bin/env python3
"""The model bench's orchestrator (CronJob banc-veille).

Every night, started by Cronicle:
  1. looks for something new: a llama.cpp numbered release, a model added to the catalogue, a recent
     GGUF model published on Hugging Face by a followed author;
  2. nothing new: exits in a few seconds, without touching bob;
  3. otherwise, downloads the models into bob's cache with Jobs WITHOUT a GPU,
     while the host's chat server is still answering the site;
  4. pauses bob's chat server (SSH, forced command banc-ctl), creates one
     disposable Job per measurement (engine × version × model × card config),
     reads the result from the pod log and writes it to S3;
  5. restarts bob's chat server, whatever happens (finally; and on bob's side, a
     2 h timer restarts it even if this pod dies).

During the window, the Kuma monitor « qwen4 (llama-server, bob) » is paused: the bench
stops the server on purpose, it is not an outage (uptime-kuma-api, installed by
pip when the pod starts).

After a night of measurements, two more outputs:
  - a summary over ntfy (topic BANC_NTFY_URL, token from the Secret
    banc-ntfy, optional): one line per measured model;
  - the public file BANC_PUBLIC_R2, which the site serves (labodeludo.dev/banc/)
    and the /banc/ page reads in the browser. Only allowed fields, checked
    values, nothing from the models' answers. Read back like a visitor
    after the upload; a failure turns monitor 87 red.

`python3 veille.py --plan` tells what would be measured, without writing or
starting anything. `python3 veille.py --publier` only republishes the public
file from index.json, after giving the older rows their split over the cards
(`vram_cartes_mio`) from their full results. Standard library + aws CLI + ssh (alpine).

What the owner reads stays in French on purpose: the Kuma push message
(SUMMARY, LAGS, and the exceptions that can end up in it), the ntfy title and
body, and every value written to S3 or to the public file.
"""
import base64
import datetime as dt
import hashlib
import json
import os
import re
import signal
import socket
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import banc

HERE = os.path.dirname(os.path.abspath(__file__))
NS = "banc-modeles"
BUCKET = os.environ.get("BANC_BUCKET", "")
SSH_TARGET = os.environ.get("BANC_SSH", "ludorl82@bob.tptpt.in")
PLAN_ONLY = "--plan" in sys.argv
PUBLISH_ONLY = "--publier" in sys.argv
SUMMARY = ["rien de neuf"]
LAGS = []                  # an engine the bench can no longer keep up with
MONITOR_MUTED = [False]    # resuming the Kuma monitor failed
NOW = dt.datetime.now(dt.timezone.utc)
START = time.time()

with open(os.path.join(HERE, "catalogue.json")) as f:
    CATALOG = json.load(f)
LIMITS = CATALOG["limites"]
CACHE = CATALOG["cache"]
CONTEXTS = CATALOG.get("contextes") or {"tailles": [], "kv": "f16"}
SUITES_VERSION = CATALOG.get("suites", {}).get("version", 1)


def log(msg):
    print(f"[veille {time.time() - START:7.1f}s] {msg}", flush=True)


def get_json(url, headers=None, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "banc-modeles", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


# --------------------------------------------------------------------------
# S3 (through the aws CLI: no boto3 in alpine)
# --------------------------------------------------------------------------

def s3_read(key, default):
    if not BUCKET:
        return default
    p = subprocess.run(["aws", "s3", "cp", f"s3://{BUCKET}/{key}", "-"], capture_output=True, text=True)
    if p.returncode != 0:
        if "Not Found" in p.stderr or "NoSuchKey" in p.stderr or "404" in p.stderr:
            return default
        raise RuntimeError(f"lecture s3://{BUCKET}/{key} : {p.stderr.strip()}")
    return json.loads(p.stdout)


def s3_write(key, obj):
    if PLAN_ONLY or not BUCKET:
        return
    subprocess.run(["aws", "s3", "cp", "-", f"s3://{BUCKET}/{key}", "--content-type", "application/json"],
                   input=json.dumps(obj, ensure_ascii=False, indent=1), text=True, check=True)


# --------------------------------------------------------------------------
# Watch: engine versions, images, recent models
# --------------------------------------------------------------------------

def image_exists(image):
    """HEAD of the manifest, anonymous token. A llama.cpp build without a CUDA
    image (it comes out a few minutes after the release, sometimes never) is
    skipped."""
    repo, tag = image.rsplit(":", 1)
    registry, path = repo.split("/", 1)
    if registry == "docker.io":
        token = get_json(f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{path}:pull")["token"]
        registry = "registry-1.docker.io"
    else:
        token = get_json(f"https://{registry}/token?scope=repository:{path}:pull")["token"]
    req = urllib.request.Request(f"https://{registry}/v2/{path}/manifests/{tag}", method="HEAD", headers={
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json, "
                  "application/vnd.docker.distribution.manifest.v2+json"})
    try:
        with urllib.request.urlopen(req, timeout=30):
            return True
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise


def version_to_measure(engine, state):
    """The version under test: the latest numbered release (v1.2.0), or the one
    already measured as long as that release has no image. Not the bNNNNN
    builds, one per change merged, dozens a day (Ludo, 2026-12-24)."""
    conf = CATALOG["moteurs"][engine]
    previous = state.get("moteurs", {}).get(engine, {}).get("version")
    # « latest » is the last release that is not a prerelease, and the builds
    # all are; the pattern says so if that ever changes.
    release = get_json(f"https://api.github.com/repos/{conf['depot']}/releases/latest")
    tag = release["tag_name"]
    if tag == previous:
        return tag
    if RELEASE.match(tag) and image_exists(conf["image"].format(version=tag)):
        return tag
    log(f"{engine}: {tag} is not a numbered release with an image, keeping {previous}")
    # The image comes a little after the release; days later, something is
    # wrong, and nobody reads the log of a green night.
    age = NOW - dt.datetime.fromisoformat(release["published_at"].replace("Z", "+00:00"))
    if age > dt.timedelta(days=3):
        LAGS.append(f"{engine} {tag} sortie depuis {age.days} jours, aucune image trouvée")
    return previous


RELEASE = re.compile(r"^v\d+\.\d+\.\d+$")


def discoveries(state):
    """Recent GGUF models from the followed authors, that bob's cards can hold."""
    d = CATALOG["decouverte"]
    seen = state.get("decouverts", {})
    # What make_plan would drop anyway must go before the `par_nuit` cut: a
    # repo that shares its id with a measured model (unsloth and ggml-org both
    # publish Muse-Glimmer) took the night's only place and nothing was run.
    named = {m["llamacpp"].split(":")[0] for m in CATALOG["modeles"] if "llamacpp" in m}
    # Without « hf- »: the catalogue's own names do not carry it, and another
    # author's Qwen4-35B-A3B is still the model the bench already follows.
    taken = {i.removeprefix("hf-") for i in [m["id"] for m in CATALOG["modeles"]]
             + [k.split("|")[2] for k in state.get("mesures", {})]}
    excluded = [re.compile(x) for x in d.get("exclure", [])]
    found = []
    for author in d["auteurs"]:
        q = urllib.parse.urlencode([("author", author), ("sort", "createdAt"), ("direction", "-1"), ("limit", "30"),
                                    ("filter", "gguf"), ("expand[]", "gguf"), ("expand[]", "createdAt"),
                                    ("expand[]", "downloads"), ("expand[]", "pipeline_tag"),
                                    ("expand[]", "tags")])
        for m in get_json(f"https://huggingface.co/api/models?{q}"):
            created = dt.datetime.fromisoformat(m["createdAt"].replace("Z", "+00:00"))
            params = (m.get("gguf") or {}).get("total") or 0
            model_id = "hf-" + m["id"].split("/")[-1].lower().removesuffix("-gguf")
            if (m["id"] in seen or m["id"] in named or model_id.removeprefix("hf-") in taken
                    or any(x.search(m["id"]) for x in excluded)
                    or NOW - created > dt.timedelta(days=d["age_max_jours"])
                    # No maximum here: this count includes the n-gram table,
                    # which stays in RAM (56 G for Qwen4-35B). placement()
                    # weighs the files instead.
                    or params < d["params_min_milliards"] * 1e9
                    or m.get("downloads", 0) < d["telechargements_min"]
                    # The bench measures chat models: a text-to-image GGUF
                    # (MOSS-Image, 2026-11-04), a speech recognition or an
                    # embeddings model has nothing to answer. No tag at all:
                    # try it, the prod Qwen3.8-27B has none.
                    or (m.get("pipeline_tag") or None) not in CHAT_TASKS
                    # Filed under a chat task all the same, but it generates
                    # no text: llama-server answers 501 to the chat (Clef-2,
                    # 2026-12-24, after 33 GB of download).
                    or NOT_CHAT_TAGS & set(m.get("tags") or [])):
                continue
            found.append({"id": model_id, "decouvert": m["id"],
                          "note": f"découvert sur Hugging Face, {params / 1e9:.1f} G paramètres, "
                                  f"{(m.get('gguf') or {}).get('architecture', '?')}"})
    found.sort(key=lambda m: m["decouvert"])
    kept, ids = [], set()
    for m in found:
        if len(kept) == d["par_nuit"]:
            break
        if m["id"] not in ids and (place := placement(m["decouvert"])):
            ids.add(m["id"])
            kept.append({**m, **place, "note": m["note"] + place["note"]})
    return kept


def placement(repo):
    """How a discovered model runs on bob: the first of `quants` that fits, on
    which cards, with its n-gram table in RAM. None = it does not fit, or its
    weight is unknown tonight; it is weighed again the next night."""
    ram_max = CATALOG["decouverte"]["table_ram_max_go"]
    room = {c["id"]: c["poids_max_go"] for c in CATALOG["configs"]}
    largest = max(room.values())
    for quant in CATALOG["decouverte"]["quants"]:
        try:
            weight = banc.weigh(repo, quant, (largest + ram_max) * 1e9)
        except (OSError, ValueError) as e:
            log(f"{repo}:{quant}: weight unknown: {e!r}")
            # A repo behind a licence form stays closed: not worth a red night.
            if getattr(e, "code", None) not in (401, 403):
                LAGS.append(f"poids de {repo} illisible")
            return None
        if not weight:
            continue
        cards, table = (round(x / 1e9, 1) for x in weight)
        if cards > largest or table > ram_max:
            log(f"{repo}:{quant}: {cards} GB on the cards, {table} GB in RAM: does not fit")
            continue
        out = {"llamacpp": f"{repo}:{quant}", "taille_max_go": round(cards + table + 1, 1),
               "note": f", {cards} Go sur les cartes" + (f", table de {table} Go en RAM" if table else "")}
        if table:
            out["args_llamacpp"] = ["-ot", "per_layer_token_embd=CPU"]
        # The usual sets of cards when one of them holds it (« does not fit on
        # one card » is an answer too), else the ones kept for the large models.
        if not any(cards <= room[c["id"]] for c in CATALOG["configs"] if not c.get("sur_demande")):
            out["configs"] = [c["id"] for c in CATALOG["configs"] if cards <= room[c["id"]]]
        return out
    return None


CHAT_TASKS = {None, "text-generation", "image-text-to-text", "any-to-any"}
NOT_CHAT_TAGS = {"decision-model"}


def make_plan(state):
    versions = {m: version_to_measure(m, state) for m in CATALOG["moteurs"]}
    new_models = discoveries(state)
    measured = state.get("mesures", {})
    plan = []
    for model in new_models + CATALOG["modeles"]:
        for engine, version in versions.items():
            if not version or engine not in model:
                continue
            for config in CATALOG["configs"]:
                # A model's « configs »: the ones it can fit on (qwen4,
                # 24.7 GB of weights, has no business on a single 3060).
                if "configs" in model and config["id"] not in model["configs"]:
                    continue
                # « sur_demande »: only for the models that name it.
                if config.get("sur_demande") and config["id"] not in model.get("configs", []):
                    continue
                key = f"{engine}|{version}|{model['id']}|{config['id']}"
                # New suites: the reference models go through them without
                # waiting for a new engine version. Version 1 has no suffix,
                # so the keys already in etat.json stay valid.
                if model.get("reference") and SUITES_VERSION > 1:
                    key += f"|s{SUITES_VERSION}"
                if key in measured:
                    continue
                # A non-reference model is measured once per engine, not on
                # every new version: the reference models are the ones that
                # tell how the engines evolve.
                if not model.get("reference") and any(
                        (p := k.split("|"))[0] == engine and p[2:4] == [model["id"], config["id"]] for k in measured):
                    continue
                plan.append({"cle": key, "moteur": engine, "version": version, "modele": model, "config": config,
                             "image": CATALOG["moteurs"][engine]["image"].format(version=version)})
    plan += context_plan(versions.get("llamacpp"), state)
    return versions, plan[:LIMITS["mesures_par_nuit"]]


def context_plan(version, state):
    """The context sizes still to measure, smallest first for each model and
    set of cards. After everything else: they wait for a night with room.
    A size that did not fit is tried once more with « kv_repli », a smaller
    cache: speed there cannot be computed from the other precision."""
    plan, done, fallback = [], state.get("contextes", {}), CONTEXTS.get("kv_repli")
    for model in CATALOG["modeles"]:
        if not version or not (model.get("reference") or model.get("contextes")) or "llamacpp" not in model:
            continue
        for config in CATALOG["configs"]:
            if config["id"] not in model.get("configs", [c["id"] for c in CATALOG["configs"] if not c.get("sur_demande")]):
                continue
            for size in sorted(CONTEXTS["tailles"]):
                kv = model.get("kv", CONTEXTS["kv"])
                seen = done.get(context_key(model["id"], config["id"], size, kv))
                if seen and seen["statut"] == "ne_rentre_pas" and fallback:
                    kv = fallback
                if context_key(model["id"], config["id"], size, kv) not in done:
                    plan.append({"cle": f"contexte|{version}|{model['id']}|{config['id']}|{size}-{kv}",
                                 "moteur": "llamacpp", "version": version, "modele": model, "config": config,
                                 "contexte": size, "kv": kv,
                                 "image": CATALOG["moteurs"]["llamacpp"]["image"].format(version=version)})
    return plan


def context_key(model_id, config_id, size, kv):
    """Without the engine's version: a size is measured once, not at each one."""
    return f"{model_id}|{config_id}|{size}|{kv}"


def smaller_did_not_fit(item, state):
    """The smaller size that did not fit on the same cards, if there is one:
    the larger cannot either, and bob's window is short."""
    for size in sorted(CONTEXTS["tailles"]):
        if size < item["contexte"]:
            seen = state.get("contextes", {}).get(context_key(item["modele"]["id"], item["config"]["id"], size, item["kv"]))
            if seen and seen["statut"] == "ne_rentre_pas":
                return size
    return None


# --------------------------------------------------------------------------
# Kubernetes (REST API, token of the ServiceAccount banc-veille)
# --------------------------------------------------------------------------

SA = "/var/run/secrets/kubernetes.io/serviceaccount"
OUT_OF_MEMORY = re.compile(r"failed to allocate|unable to allocate|out of memory|cudaMalloc failed", re.I)
# The engine does not know this model: nothing to measure, on any config, with
# this version. « unknown model architecture: 'moss_image' » (llama.cpp
# b11977, 2026-11-04: it dies in 0.2 s, before opening its port).
UNSUPPORTED = re.compile(r"unknown model architecture|unknown architecture|unsupported model architecture", re.I)


def k8s(method, path, body=None, raw=False):
    with open(f"{SA}/token") as f:
        token = f.read()
    req = urllib.request.Request(f"https://kubernetes.default.svc{path}", method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60, context=ssl.create_default_context(cafile=f"{SA}/ca.crt")) as r:
        data = r.read()
    return data.decode("utf-8", "replace") if raw else json.loads(data)


# « Directory », not DirectoryOrCreate: with the models' volume not mounted, the
# job must fail, not download 300 GB onto bob's system disk.
CACHE_VOLUME = {"name": "cache", "hostPath": {"path": CACHE["chemin"], "type": "Directory"}}


def download_limit(cache):
    """The annotation that caps what a pod receives (the CNI's bandwidth
    plugin), so a model does not fill the home Internet link: on 2026-12-27
    two downloads at full speed put it in alarm, and with it the tunnel to
    the API server. The NAS is not slowed down: the node mounts it, not the
    pod. The first 600 MB or so pass at full speed."""
    return {"kubernetes.io/ingress-bandwidth": cache["debit_max"]} if cache.get("debit_max") else {}


def named_repos():
    """The Hugging Face repos the catalogue names: kept on bob, archived.
    Not the one-off models (« ponctuel »): see one_offs."""
    return sorted({m["llamacpp"].rsplit(":", 1)[0] for m in CATALOG["modeles"]
                   if "llamacpp" in m and not m.get("ponctuel")})


def one_offs(measured):
    """The one-off models' sources, (still to measure, measured). The Q8 of
    every model weigh 370 GB together: each leaves bob once it is measured."""
    done = {tuple(k.split("|")[2:4]) for k in measured}
    todo, over = [], []
    for m in CATALOG["modeles"]:
        if m.get("ponctuel"):
            (over if all((m["id"], c) in done for c in m["configs"]) else todo).append(m["llamacpp"])
    return todo, over


def nas_answers():
    """A pod whose NFS server is down never starts, and the night waits for
    it: so ask first, and do without the NAS when it does not answer."""
    arch = CACHE.get("archive")
    if not arch:
        return False
    try:
        socket.create_connection((arch["serveur"], 2049), timeout=5).close()
        return True
    except OSError as e:
        log(f"NAS unreachable: {e}")
        return False


def nas_volume():
    arch = CACHE["archive"]
    return {"name": "archive", "nfs": {"server": arch["serveur"], "path": arch["chemin"]}}


def cache_manifest(name, mode, measured=()):
    """A job over the files only: no GPU, no server. « archive » adds the NAS."""
    arch = CACHE.get("archive") or {}
    todo, over = one_offs(measured)
    keep = named_repos()
    if mode == "menage":
        keep = sorted({*keep, *(s.rsplit(":", 1)[0] for s in todo)})
    params = {"garder": keep, "mesures": over, "jours": CACHE["jours_decouvertes"], "max_go": arch.get("max_go", 0),
              "ponctuels": sorted({*todo, *over})}
    volumes = [CACHE_VOLUME, {"name": "scripts", "configMap": {"name": "banc-scripts"}}]
    mounts = [{"name": "cache", "mountPath": "/cache", "readOnly": mode == "archive"},
              {"name": "scripts", "mountPath": "/banc", "readOnly": True}]
    if mode == "archive":
        volumes.append(nas_volume())
        mounts.append({"name": "archive", "mountPath": "/archive"})
    env = {"BANC_MODE": mode, "BANC_SOURCE": "", "BANC_PARAMS": json.dumps(params),
           "NVIDIA_VISIBLE_DEVICES": "void"}
    return {"apiVersion": "batch/v1", "kind": "Job",
            "metadata": {"name": name, "namespace": NS, "labels": {"app": "banc-modeles", "banc/mode": mode}},
            "spec": {"backoffLimit": 0, "activeDeadlineSeconds": 600 if mode == "menage" else 3 * 3600,
                     "ttlSecondsAfterFinished": 172800,
                     "template": {"metadata": {"labels": {"app": "banc-modeles"}}, "spec": {
                         "nodeSelector": {"kubernetes.io/hostname": "bob"}, "restartPolicy": "Never",
                         "containers": [{"name": "banc", "image": "python:3.13-slim",
                                         "command": ["python3", "-u", "/banc/banc.py"],
                                         "env": [{"name": k, "value": v} for k, v in env.items()],
                                         "volumeMounts": mounts,
                                         "resources": {"requests": {"cpu": "100m", "memory": "128Mi"}}}],
                         "volumes": volumes}}}}


def cache_job(mode, measured=()):
    """Cleanup or archive. A failure never costs the night its measurements,
    but turns monitor 87 red: a cleanup that stops is a disk that fills.
    True when it worked."""
    try:
        if mode == "archive" and not nas_answers():
            raise RuntimeError("le NAS ne répond pas")
        r = run_job({"cle": mode, "mesures": list(measured)}, mode)
    except Exception as e:
        r = {"statut": "echec", "erreurs": [str(e)[:200]]}
    log(f"{mode}: {json.dumps(r, ensure_ascii=False)}")
    if r.get("statut") != "ok":
        lag = f"{mode} des modèles en échec : {(r.get('erreurs') or ['?'])[-1]}"
        if lag not in LAGS:
            LAGS.append(lag)
    return r.get("statut") == "ok"


def minutes_for(item):
    """« minutes » of a model: a slow one that reasons needs more than the rest.
    So does a very long context: a card that reads 300 tokens a second takes
    15 minutes to fill 256k once."""
    usual = LIMITS["minutes_par_mesure"]
    if item.get("contexte", 0) > 131072:
        usual = LIMITS["minutes_tres_long"]
    return item["modele"].get("minutes", usual)


def manifest(name, item, mode, file=None):
    engine, config = item["moteur"], item["config"]
    params = dict(CATALOG["mesure"], minutes=minutes_for(item),
                  taille_max_go=item["modele"].get("taille_max_go", LIMITS["taille_max_go"]),
                  libre_min_go=CACHE["libre_min_go"])
    if item.get("contexte"):
        params.update(contexte=item["contexte"], rempli=True)
    gpu = mode == "mesure"
    cards = config["cartes"]
    server = {"args": ["-m", f"/cache/{file}", "-ngl", "999", "-c", str(params["contexte"]),
                       "--host", "127.0.0.1", "--port", "8080", "--jinja",
                       *item["modele"].get("args_llamacpp", [])], "env": []}
    if item.get("contexte"):
        # One slot, so the whole context is one prompt's; no copy of the
        # prompts in RAM, several GB each at 128k.
        server["args"] += ["-np", "1", "--cache-ram", "0", "-ctk", item["kv"], "-ctv", item["kv"]]
    server.update(name="serveur", image=item["image"], restartPolicy="Always",
                  volumeMounts=[{"name": "cache", "mountPath": "/cache"}],
                  resources={"requests": {"cpu": "1", "memory": "4Gi"}})
    # The server's container gets every card and CUDA narrows them: bob's CDI
    # spec only names cards by index, which moves when a card leaves, so the
    # set's UUIDs cannot go in NVIDIA_VISIBLE_DEVICES.
    server["env"].append({"name": "NVIDIA_VISIBLE_DEVICES", "value": "all" if gpu else "void"})
    if gpu:
        server["env"] += [{"name": "CUDA_DEVICE_ORDER", "value": "PCI_BUS_ID"},
                          {"name": "CUDA_VISIBLE_DEVICES", "value": cards}]
    bench = {"name": "banc", "image": "python:3.13-slim", "command": ["python3", "-u", "/banc/banc.py"],
             "env": [{"name": k, "value": v} for k, v in {
                 "BANC_MODE": mode, "BANC_URL": "http://127.0.0.1:8080",
                 "BANC_SOURCE": item["modele"][engine], "BANC_PARAMS": json.dumps(params),
                 # Every card for nvidia-smi: the bench reads the video memory
                 # of each one, it allocates none.
                 "NVIDIA_VISIBLE_DEVICES": "all" if gpu else "void"}.items()],
             "volumeMounts": [{"name": "cache", "mountPath": "/cache"},
                              {"name": "scripts", "mountPath": "/banc", "readOnly": True}],
             "resources": {"requests": {"cpu": "100m", "memory": "128Mi"}}}
    spec = {"nodeSelector": {"kubernetes.io/hostname": "bob"}, "restartPolicy": "Never",
            # llama.cpp has nothing to download itself: the bench does it.
            "initContainers": [] if mode == "prefetch" else [server],
            "containers": [bench],
            "volumes": [CACHE_VOLUME, {"name": "scripts", "configMap": {"name": "banc-scripts"}}]}
    if mode == "prefetch" and nas_answers():
        spec["volumes"].append(nas_volume())
        bench["volumeMounts"].append({"name": "archive", "mountPath": "/archive", "readOnly": True})
    if gpu:
        spec["runtimeClassName"] = "nvidia-cdi"
    deadline = minutes_for(item) * 60 if gpu else 3 * 3600
    return {"apiVersion": "batch/v1", "kind": "Job",
            "metadata": {"name": name, "namespace": NS, "labels": {"app": "banc-modeles", "banc/mode": mode}},
            "spec": {"backoffLimit": 0, "activeDeadlineSeconds": deadline, "ttlSecondsAfterFinished": 172800,
                     "template": {"metadata": {"labels": {"app": "banc-modeles"},
                                               "annotations": download_limit(CACHE) if mode == "prefetch" else {}},
                                  "spec": spec}}}


def run_job_raw(job, marker):
    """Creates a ready-made Job, waits for it to end, returns the JSON that
    follows `marker` in its log (None without one). For the speech bench
    (veille_voix.py, which borrows this module's helpers)."""
    name = job["metadata"]["name"]
    k8s("POST", f"/apis/batch/v1/namespaces/{NS}/jobs", job)
    log(f"{name}: started")
    while True:
        time.sleep(10)
        st = k8s("GET", f"/apis/batch/v1/namespaces/{NS}/jobs/{name}").get("status", {})
        if st.get("succeeded") or st.get("failed"):
            break
    out = None
    for pod in k8s("GET", f"/api/v1/namespaces/{NS}/pods?labelSelector=job-name%3D{name}")["items"]:
        try:
            pod_log = k8s("GET", f"/api/v1/namespaces/{NS}/pods/{pod['metadata']['name']}/log", raw=True)
        except urllib.error.HTTPError:
            continue
        for l in pod_log.splitlines():
            if l.startswith(marker):
                out = json.loads(l[len(marker):])
    return out


def run_job(item, mode, file=None):
    """Creates the Job, waits for it to end, returns the BANC-RESULTAT dict (or a failure)."""
    digest = hashlib.sha1(f"{item['cle']}|{mode}|{time.time()}".encode()).hexdigest()[:8]
    name = f"banc-{mode[:4]}-{NOW:%m%d}-{digest}"
    k8s("POST", f"/apis/batch/v1/namespaces/{NS}/jobs",
        cache_manifest(name, mode, item["mesures"]) if mode in ("menage", "archive") else manifest(name, item, mode, file))
    log(f"{name}: {mode} {item['cle']}")
    while True:
        time.sleep(10)
        st = k8s("GET", f"/apis/batch/v1/namespaces/{NS}/jobs/{name}").get("status", {})
        if st.get("succeeded") or st.get("failed"):
            break
    pods = k8s("GET", f"/api/v1/namespaces/{NS}/pods?labelSelector=job-name%3D{name}")["items"]
    out = None
    for pod in pods:
        try:
            pod_log = k8s("GET", f"/api/v1/namespaces/{NS}/pods/{pod['metadata']['name']}/log?container=banc", raw=True)
        except urllib.error.HTTPError:
            continue
        for line in pod_log.splitlines():
            if line.startswith("BANC-RESULTAT "):
                out = json.loads(line[len("BANC-RESULTAT "):])
        # A server stuck in a restart loop shows up here. Out of memory in
        # its log = the model does not fit on these cards: a result, not a
        # bench failure.
        for c in pod.get("status", {}).get("initContainerStatuses", []):
            if out is not None and c["name"] == "serveur":
                out["redemarrages_serveur"] = c.get("restartCount", 0)
                if out.get("statut") == "echec" and c.get("restartCount"):
                    try:
                        previous = k8s("GET", f"/api/v1/namespaces/{NS}/pods/{pod['metadata']['name']}"
                                              "/log?container=serveur&previous=true", raw=True)
                    except urllib.error.HTTPError:
                        previous = ""
                    oom = [l for l in previous.splitlines() if OUT_OF_MEMORY.search(l)]
                    unknown = [l for l in previous.splitlines() if UNSUPPORTED.search(l)]
                    if unknown:
                        out["statut"] = "non_supporte"
                        out["erreurs"] = out.get("erreurs", []) + [unknown[-1].strip()[:300]]
                    elif oom:
                        out["statut"] = "ne_rentre_pas"
                        out["erreurs"] = out.get("erreurs", []) + [oom[-1].strip()[:300]]
    return out or {"statut": "echec", "erreurs": [f"pas de BANC-RESULTAT dans {name} ({st})"]}


def ssh_bob(action):
    p = subprocess.run(["ssh", "-i", "/etc/banc-ssh/id_ed25519", "-o", "BatchMode=yes",
                        "-o", "UserKnownHostsFile=/etc/banc-hotes/known_hosts", "-o", "StrictHostKeyChecking=yes",
                        "-o", "ConnectTimeout=15", SSH_TARGET, action],
                       capture_output=True, text=True, timeout=900)
    log(f"bob {action} (code {p.returncode}): {p.stdout.strip()} {p.stderr.strip()}")
    if p.returncode != 0:
        raise RuntimeError(f"ssh bob {action} : code {p.returncode}")
    return p.stdout.strip()


# THE NIGHT LEASE (2026-12-09). The night session (nixos-iac
# scripts/night/bob-lease.sh) puts a lease on bob while it uses its model;
# `banc-ctl pause` then refuses to stop it (code 3). We wait for the lease to
# drop BEFORE pausing the Kuma monitor: during the wait, the server answers the
# night and stays monitored. Past BANC_ATTENTE_BAIL_MIN, the window is
# abandoned: the job turns red and says so, nothing is stopped.
def wait_for_lease(minutes=None, step=300):
    minutes = int(os.environ.get("BANC_ATTENTE_BAIL_MIN", "60")) if minutes is None else minutes
    deadline = time.time() + minutes * 60
    while True:
        status = ssh_bob("etat")
        lease = next((l.split(":", 1)[1].strip() for l in status.splitlines() if l.startswith("bail:")), "libre")
        if lease == "libre":
            return
        if time.time() >= deadline:
            raise RuntimeError(f"bob occupé par la nuit ({lease}) depuis {minutes} min : fenêtre abandonnée")
        log(f"bob busy with the night ({lease}): trying again in {step // 60} min")
        time.sleep(step)


# --------------------------------------------------------------------------

def card_split(config, vram):
    """How a run sat on its cards: [[peak, size], ...] in MiB, one pair per
    card of the set, in the set's order. The bench samples every card of bob
    (`vram.pic_mio`, keyed by nvidia-smi's index); the set's `cartes` says
    which ones ran the model, by UUID (`vram.uuid` gives each index's) or, in
    the results of before 2026-12-27, by index. "all", in the results of before the catalogue
    named the cards, is every card sampled. None when a card of the set is
    missing."""
    if not isinstance(config, dict) or not isinstance(vram, dict):
        return None
    peaks, sizes = vram.get("pic_mio") or {}, vram.get("total_mio") or {}
    cards = str(config.get("cartes", ""))
    index = {uuid: i for i, uuid in (vram.get("uuid") or {}).items()}
    out = []
    for i in sorted(peaks, key=int) if cards == "all" and peaks else [index.get(c, c) for c in cards.split(",")]:
        pair = [peaks.get(i), sizes.get(i)]
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in pair):
            return None
        out.append(pair)
    return out


def backfill_cards(rows):
    """Gives the rows measured before `vram_cartes_mio` existed their split,
    from each run's full result, which always had it. A row left at None is
    read again at each pass, so a split `card_split` learns to read later is
    not lost. Returns True if a row changed."""
    changed = False
    for r in rows:
        if (r.get("vram_cartes_mio") is not None or r.get("statut") != "ok" or r.get("moteur") not in ENGINE_LABELS
                or not r.get("fichier")):
            continue
        try:
            full = s3_read(r["fichier"], {})
        except (RuntimeError, ValueError) as e:
            log(f"card split: {r['fichier']} unreadable ({e}), tried again next time")
            continue
        split = card_split(full.get("config"), full.get("vram"))
        if split is not None or "vram_cartes_mio" not in r:
            r["vram_cartes_mio"] = split
            changed = True
    return changed


def catch_up(index):
    """Brings the rows of index.json and contextes.json up to date with the
    fields added since they were measured. Returns True if a row changed."""
    changed = backfill_cards(index)
    if changed:
        s3_write("index.json", index)
    if backfill_cards(CONTEXT_ROWS):
        s3_write("contextes.json", CONTEXT_ROWS)
        changed = True
    return changed


def summarize(s3_key, item, r):
    perf = r.get("perf") or {}
    context = {"contexte": item["contexte"], "cache_kv": item["kv"], "ttft_plein_s": perf.get("ttft_plein_s"),
               "jetons_prompt": perf.get("jetons_prompt")} if item.get("contexte") else {}
    return {**context, "cle": item["cle"], "fichier": s3_key, "date": NOW.isoformat(timespec="seconds"),
            "moteur": item["moteur"], "version": item["version"], "modele": item["modele"]["id"],
            "config": item["config"]["id"], "statut": r.get("statut"), "quant": r.get("quant"),
            "taille_go": r.get("taille_go"),
            "part_gpu": r.get("part_gpu"), "decode_jps": perf.get("decode_jps"),
            "prefill_jps": perf.get("prefill_jps"), "ttft_court_s": perf.get("ttft_court_s"),
            "chargement_s": r.get("chargement_s"), "vram_pic_total_mio": (r.get("vram") or {}).get("pic_total_mio"),
            "vram_cartes_mio": card_split(item["config"], r.get("vram")) if r.get("statut") == "ok" else None,
            "qualite": {k: f"{v['score']}/{v['sur']}" for k, v in (r.get("qualite") or {}).items() if "score" in v}}


def record(state, index, item, r, start_vram=None):
    s3_key = f"resultats/{NOW:%Y/%m/%d}/{item['cle'].replace('|', '_').replace('/', '-')}.json"
    full = {"schema": 1, "date": NOW.isoformat(timespec="seconds"), "moteur": item["moteur"],
            "version": item["version"], "image": item["image"], "modele": item["modele"],
            "config": item["config"], "vram_depart": start_vram, **r}
    if item.get("contexte"):
        # A list of their own: whoever reads index.json takes a model's latest
        # run, and must not land on a speed with the context full.
        full.update(contexte=item["contexte"], cache_kv=item["kv"])
        s3_write(s3_key, full)
        state.setdefault("contextes", {})[context_key(item["modele"]["id"], item["config"]["id"], item["contexte"],
                                                      item["kv"])] = {"fichier": s3_key, "statut": r.get("statut")}
        # The site shows the first row it finds for a size: a run made again
        # replaces the old one. A failure does not erase a result.
        if r.get("statut") != "echec":
            same = (item["modele"]["id"], item["config"]["id"], item["contexte"], item["kv"])
            CONTEXT_ROWS[:] = [x for x in CONTEXT_ROWS
                               if (x["modele"], x["config"], x["contexte"], x["cache_kv"]) != same]
        CONTEXT_ROWS.append(summarize(s3_key, item, r))
        s3_write("etat.json", state)
        s3_write("contextes.json", CONTEXT_ROWS)
        return
    s3_write(s3_key, full)
    state.setdefault("mesures", {})[item["cle"]] = s3_key
    index.append(summarize(s3_key, item, r))
    s3_write("etat.json", state)
    s3_write("index.json", index)


CONTEXT_ROWS = []          # contextes.json, read once by main()


def main():
    CONTEXT_ROWS[:] = s3_read("contextes.json", [])
    if PUBLISH_ONLY:
        index = s3_read("index.json", [])
        catch_up(index)
        return 0 if publish(index) else 1
    state = s3_read("etat.json", {})
    versions, plan = make_plan(state)
    log(f"versions under test: {versions}")
    if not plan:
        log("nothing new: bob is not touched")
        # A field the older rows lacked is worth a publication of its own.
        if not PLAN_ONLY:
            index = s3_read("index.json", [])
            if catch_up(index) and not publish(index):
                SUMMARY[0] += " ; fichier public NON publié"
                return 1
        return 0
    for item in plan:
        log(f"planned: {item['cle']}")
    if PLAN_ONLY:
        return 0
    index = s3_read("index.json", [])
    catch_up(index)
    for engine, version in versions.items():
        if version:
            old = state.get("moteurs", {}).get(engine, {})
            if old.get("version") != version:
                state.setdefault("moteurs", {})[engine] = {"version": version, "date": NOW.isoformat()}

    # 0. Room for tonight's downloads. Only on nights that download: the
    # cache does not grow on the others.
    # A measured one-off is deleted only once the NAS has it.
    measured = state.get("mesures", {})
    safe = not CACHE.get("archive") or cache_job("archive", measured)
    cache_job("menage", measured if safe else {})

    # 1. Downloads, without a GPU, once per (engine, source).
    prefetched, ready, answered = {}, [], 0
    for item in plan:
        # The size too: the download also says whether the model goes that far.
        source = (item["moteur"], item["modele"][item["moteur"]], item.get("contexte"))
        if source not in prefetched:
            prefetched[source] = run_job(item, "prefetch")
        pre = prefetched[source]
        if pre.get("statut") == "ok":
            ready.append((item, pre.get("fichier"), pre.get("taille_go"), pre.get("quant")))
        elif pre.get("statut") in ("trop_gros", "introuvable", "contexte_trop_grand"):
            record(state, index, item, pre)              # final answer, no retry
            answered += 1
        else:
            log(f"download failed, retrying next night: {item['cle']} {pre}")
            LAGS.extend(e for e in pre.get("erreurs", []) if e.startswith("disque plein") and e not in LAGS)
    for item in plan:
        if item["modele"].get("decouvert"):
            state.setdefault("decouverts", {})[item["modele"]["decouvert"]] = NOW.isoformat()
    s3_write("etat.json", state)
    if not ready and answered == len(plan):
        SUMMARY[0] = f"{answered} réponse(s) sans mesure"
        return 0 if publish(index) else 1
    if not ready:
        SUMMARY[0] = "aucun téléchargement réussi"
        return 1

    # 2. The window: bob's chat server paused, the measurements, the resume.
    failures = 0
    rejected = {}       # (engine, version, model) → non_supporte result
    wait_for_lease()
    kuma_monitor(pause=True)
    try:
        start_vram = ssh_bob("pause")
        paused_at = time.time()
        try:
            for item, file, size, quant in ready:
                # The window counts from the pause: downloads take nothing
                # away from the chat, so they do not eat into the window.
                if time.time() - paused_at > LIMITS["fenetre_minutes"] * 60:
                    log(f"window elapsed, postponed: {item['cle']}")
                    continue
                rejection = rejected.get((item["moteur"], item["version"], item["modele"]["id"]))
                if rejection:
                    # Same file, same engine: the other cards change nothing.
                    # No GPU for nothing.
                    log(f"{item['cle']}: unsupported (seen on {rejection['config_vue']}), skipped")
                    record(state, index, item, {k: v for k, v in rejection.items() if k != "vram"}, start_vram)
                    continue
                if item.get("contexte") and (smaller := smaller_did_not_fit(item, state)):
                    log(f"{item['cle']}: {smaller} already did not fit, skipped")
                    record(state, index, item, {"statut": "ne_rentre_pas", "deduit_de": smaller, "taille_go": size,
                                                "quant": quant}, start_vram)
                    continue
                r = run_job(item, "mesure", file)
                r.setdefault("taille_go", size)
                r.setdefault("quant", quant)
                failures += r.get("statut") == "echec"
                if r.get("statut") == "non_supporte":
                    rejected[(item["moteur"], item["version"], item["modele"]["id"])] = dict(
                        r, config_vue=item["config"]["id"])
                log(f"{item['cle']}: {json.dumps(summarize('', item, r), ensure_ascii=False)}")
                record(state, index, item, r, start_vram)
        finally:
            ssh_bob("reprise")
    finally:
        # After « reprise », which returns once the 27B is loaded: the
        # monitor resumes on a server that answers.
        MONITOR_MUTED[0] = not kuma_monitor(pause=False)
    if CACHE.get("archive"):
        cache_job("archive", state.get("mesures", {}))
    SUMMARY[0] = f"{len(ready)} mesures, {failures} en échec"
    if rejected:
        SUMMARY[0] += f", {len(rejected)} modèle(s) non pris en charge"
    night = [r for r in index + CONTEXT_ROWS if r.get("date") == NOW.isoformat(timespec="seconds")]
    ntfy_summary(night)
    if not publish(index):
        SUMMARY[0] += " ; fichier public NON publié"
        return 1
    return 1 if failures else 0


# --------------------------------------------------------------------------
# The outputs: the ntfy summary and the public file
# --------------------------------------------------------------------------

# « non_supporte » stays out of the public file: a model the engine cannot
# read says nothing about the engine or the cards (the /banc/ page does not
# know it either). It stays in index.json and in the ntfy summary.
STATUSES = {"ok", "ne_rentre_pas", "trop_gros", "echec", "introuvable"}
NAME_OK = re.compile(r"^[a-z0-9][a-z0-9._-]{0,80}$")
VERSION_OK = re.compile(r"^[0-9a-z][0-9a-z.]{0,30}$")
# The hyphen is for unsloth's « UD-Q4_K_XL »: without it, the public file
# dropped the quantization of the lab's own chat model.
QUANT_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,19}$")
SCORE_OK = re.compile(r"^\d{1,3}/\d{1,3}$")
NUMBERS = ("taille_go", "part_gpu", "decode_jps", "prefill_jps", "ttft_court_s", "chargement_s",
           "vram_pic_total_mio")
# Only these engines reach the public file. index.json still holds the Ollama
# runs, measured until 2026-12-23: kept in the bucket, no longer published.
ENGINE_LABELS = {"llamacpp": "llama.cpp"}
# The suites that reach the public file and the ntfy summary, with their
# file. A suite missing here is measured and kept in index.json, never
# published.
SUITES = {"base": "test-base.json", "outils-ha": "test-outils-ha.json",
          "quebecois": "test-quebecois.json", "nuit-verdicts": "test-nuit-verdicts.json",
          "outils-mcp": "test-outils-mcp.json"}
SUITE_LABELS = {"base": "base", "outils-ha": "outils", "quebecois": "québécois",
                "nuit-verdicts": "verdicts de nuit", "outils-mcp": "outils MCP"}
CARD_LABELS = {"1x3060": "1 carte", "2x3060": "2 cartes", "3x3060": "3 cartes"}
STATUS_LABELS = {"ne_rentre_pas": "n'entre pas", "trop_gros": "trop gros", "echec": "échec",
                 "contexte_trop_grand": "plus que son maximum",
                 "introuvable": "introuvable", "non_supporte": "non pris en charge par le moteur"}


# A model's official name and its page: what the author publishes it under on
# Hugging Face. Letters as the author wrote them, nothing else.
OFFICIAL_NAME_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._-]{0,80}$")
REPO_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
DAY_OK = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def official(repo):
    """The official name of the model a GGUF repo holds, and the repo of its
    author: Hugging Face names the model a quantization was made from
    (« baseModels »). unsloth/Qwen3.8-27B-GGUF → Qwen3.8-27B, Qwen/Qwen3.8-27B.
    Without one, the repo is the author's own: its name, without « -GGUF »."""
    info = get_json(f"https://huggingface.co/api/models/{urllib.parse.quote(repo)}?expand[]=baseModels")
    bases = [b.get("id") for b in (info.get("baseModels") or {}).get("models") or [] if b.get("id")]
    base = bases[0] if bases else repo
    return {"nom": re.sub(r"(?i)-gguf$", "", base.split("/")[-1]), "depot": base}


def released(repo):
    """The day (UTC) the author's repo was created on Hugging Face: the nearest
    thing to a release date the hub knows. It is the repo's day, not the
    announcement's (openai/gpt-oss-20b: created 2025-08-04, announced the 5th),
    and a variant's repo dates the variant (a QAT repo, not its family)."""
    info = get_json(f"https://huggingface.co/api/models/{urllib.parse.quote(repo)}?expand[]=createdAt")
    day = str(info.get("createdAt", ""))[:10]
    return day if DAY_OK.match(day) else None


def release_days(known, shown):
    """Adds « sortie » to every published model of modeles.json that has a
    repo and no answer yet: a new model the night it is named, the ones named
    before the field existed at the next pass. Asked once: a repo that is gone
    or says nothing keeps None. A rate limit postpones the rest to the next
    night; another failure too, and says so (LAGS). The quantizations of one
    model share its repo: asked once for all of them."""
    days = {}
    for model_id in sorted(shown & known.keys()):
        v = known[model_id]
        if "sortie" in v or not REPO_OK.match(str(v.get("depot", ""))):
            continue
        try:
            if v["depot"] not in days:
                days[v["depot"]] = released(v["depot"])
                time.sleep(1)       # same anonymous limit as the names
            v["sortie"] = days[v["depot"]]
        except (OSError, ValueError) as e:
            log(f"{model_id}: release day unknown ({v['depot']}): {e!r}")
            if getattr(e, "code", None) == 429:
                break
            if getattr(e, "code", None) in (401, 403, 404):
                v["sortie"] = days[v["depot"]] = None
            else:
                LAGS.append(f"date de sortie de {model_id} illisible")


def gguf_repo(model_id, rows):
    """The Hugging Face repo a model was measured from: the catalogue's, else
    the one its latest results recorded (a discovered model is in no catalogue)."""
    for m in CATALOG["modeles"]:
        if m["id"] == model_id and "llamacpp" in m:
            return m["llamacpp"].rsplit(":", 1)[0]
    files = [r["fichier"] for r in sorted(rows, key=lambda r: str(r.get("date", "")), reverse=True)
             if r.get("modele") == model_id and r.get("moteur") == "llamacpp" and r.get("fichier")]
    for key in files[:3]:
        source = (s3_read(key, {}).get("modele") or {}).get("llamacpp")
        if source:
            return source.rsplit(":", 1)[0]
    return None


def model_names(index):
    """{model id: {nom, depot, sortie}} for every published model, kept in the
    bucket (modeles.json) so Hugging Face is asked once per model: the night a
    model is first published, discovered or named in the catalogue alike. A
    « nom » in the catalogue wins over Hugging Face's. A name that cannot be
    read is asked again the next night, and says so (LAGS). « sortie » is the
    day the author's repo was created (release_days)."""
    known = s3_read("modeles.json", {})
    before = json.dumps(known, sort_keys=True)
    rows = index + CONTEXT_ROWS
    shown = {r["modele"] for r in rows if public_row(r) or public_context_row(r)}
    for model_id in sorted(shown):
        if model_id not in known:
            repo = gguf_repo(model_id, rows)
            if not repo:
                log(f"{model_id}: no Hugging Face repo on record, no official name")
                continue
            try:
                known[model_id] = official(repo)
                time.sleep(1)       # dozens of models the first night: stay under the anonymous limit
            except (OSError, ValueError) as e:
                log(f"{model_id}: official name unknown ({repo}): {e!r}")
                if getattr(e, "code", None) == 429:
                    break           # asked too much tonight: the rest the next night
                # A repo deleted or closed since stays so: not worth a red night.
                if getattr(e, "code", None) not in (401, 403, 404):
                    LAGS.append(f"nom officiel de {model_id} illisible")
                continue
        entry = next((m for m in CATALOG["modeles"] if m["id"] == model_id), {})
        if entry.get("nom"):
            known[model_id]["nom"] = entry["nom"]
    release_days(known, shown)
    if json.dumps(known, sort_keys=True) != before:
        s3_write("modeles.json", known)
    return known


def public_names(known):
    """modeles.json → the public file's « modeles », under the public ids
    (without « hf- »). Same rule as the rows: a value that does not look like
    a name or a repo is dropped, never passed through."""
    out = {}
    for model_id, v in sorted(known.items()):
        public_id = str(model_id).removeprefix("hf-")
        if (not NAME_OK.match(public_id) or is_excluded(str(model_id)) or not isinstance(v, dict)
                or not OFFICIAL_NAME_OK.match(str(v.get("nom", "")))):
            continue
        out[public_id] = {"nom": v["nom"]}
        if REPO_OK.match(str(v.get("depot", ""))):
            out[public_id]["depot"] = v["depot"]
            if DAY_OK.match(str(v.get("sortie", ""))):
                out[public_id]["sortie"] = v["sortie"]
    return out


def is_excluded(model_id):
    """A test model (ggml-org « spec-for-testing ») is not a result."""
    return any(re.search(x, model_id) for x in CATALOG["decouverte"].get("exclure", []))


def public_cards(split, config_id):
    """The split of a run over its cards, or None: one [peak, size] pair of
    whole MiB per card of the set, a peak no bigger than its card. The site
    drops a list of another length (labodeludo.dev src/lib/banc.ts)."""
    count = next((len(c["cartes"].split(",")) for c in CATALOG["configs"] if c["id"] == config_id), 0)
    if not isinstance(split, list) or len(split) != count:
        return None
    for pair in split:
        if (not isinstance(pair, list) or len(pair) != 2
                or not all(isinstance(v, int) and not isinstance(v, bool) for v in pair)
                or not 1024 <= pair[1] <= 2 ** 20 or not 0 <= pair[0] <= pair[1]):
            return None
    return split


def public_row(r):
    """One index.json row → one public row, or None. Allowlist of fields,
    every value checked: an unexpected value drops the row, never goes
    through as is (a model's name comes from Hugging Face)."""
    model = str(r.get("modele", "")).removeprefix("hf-")
    if (r.get("moteur") not in ENGINE_LABELS or r.get("statut") not in STATUSES
            or r.get("config") not in {c["id"] for c in CATALOG["configs"]}
            or not NAME_OK.match(model) or is_excluded(r.get("modele", ""))
            or not VERSION_OK.match(str(r.get("version", "")))
            or not re.match(r"^\d{4}-\d{2}-\d{2}T", str(r.get("date", "")))):
        return None
    out = {"date": r["date"][:10], "moteur": r["moteur"], "version": r["version"], "modele": model,
           "config": r["config"], "statut": r["statut"]}
    if r.get("quant") and QUANT_OK.match(str(r["quant"])):
        out["quant"] = r["quant"]
    for k in NUMBERS:
        v = r.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v < 1e7:
            out[k] = v
    cards = public_cards(r.get("vram_cartes_mio"), r["config"]) if r["statut"] == "ok" else None
    if cards:
        out["vram_cartes_mio"] = cards
    out["qualite"] = {k: v for k, v in (r.get("qualite") or {}).items()
                      if k in SUITES and SCORE_OK.match(str(v))}
    return out


def public_context_row(r):
    """The same for a row of contextes.json: a list apart in the public file,
    so that a page reading « mesures » never mixes the two."""
    capped = r.get("statut") == "contexte_trop_grand"
    out = public_row({**r, "statut": "ok"} if capped else r)
    if not out or r.get("contexte") not in CONTEXTS["tailles"] or r.get("cache_kv") not in ("f16", "q8_0"):
        return None
    del out["qualite"]
    out.update(statut=r["statut"], contexte=r["contexte"], cache_kv=r["cache_kv"])
    for k in ("ttft_plein_s", "jetons_prompt"):
        if isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool) and 0 <= r[k] < 1e7:
            out[k] = r[k]
    return out


def upload_r2(body, target=None):
    """Drops the file into the R2 bucket served by the Worker labodeludo-live
    (cloudflare-iac). It is the only target since 2026-12-19: the site is
    on Cloudflare Pages, which takes no file dropped beside it, and the S3
    copy was stopped. Without the R2 key (Secret banc-modeles-r2), the upload
    is a failure: nothing else would publish the file. `target`: another
    file of the same bucket (the speech bench's, veille_voix.py)."""
    target = target or os.environ.get("BANC_PUBLIC_R2")
    key, secret, endpoint = (os.environ.get(k) for k in ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_ENDPOINT"))
    if not (key and secret and endpoint):
        log("public file: R2 key missing (Secret banc-modeles-r2), nothing published")
        return False
    # The R2 key replaces the AWS key for this call only. The two checksum
    # settings: recent aws CLI versions add one by default, which R2 does
    # not always accept.
    env = dict(os.environ, AWS_ACCESS_KEY_ID=key, AWS_SECRET_ACCESS_KEY=secret,
               AWS_REGION="auto", AWS_DEFAULT_REGION="auto",
               AWS_REQUEST_CHECKSUM_CALCULATION="when_required",
               AWS_RESPONSE_CHECKSUM_VALIDATION="when_required")
    p = subprocess.run(["aws", "s3", "cp", "-", target, "--endpoint-url", endpoint,
                        "--content-type", "application/json", "--only-show-errors"],
                       input=body, text=True, capture_output=True, env=env)
    if p.returncode != 0:
        log(f"public file: upload to R2 failed: {p.stderr.strip()}")
        return False
    return True


def publish(index):
    """Writes the public file to R2, then reads it back like a visitor.
    Returns False if either fails (monitor 87 turns red). Without
    BANC_PUBLIC_R2, does nothing and returns True."""
    target, url = os.environ.get("BANC_PUBLIC_R2"), os.environ.get("BANC_PUBLIC_URL")
    if not target or PLAN_ONLY:
        return True
    rows = [x for x in (public_row(r) for r in index) if x]
    # The names never cost the night its figures: at worst, none tonight.
    try:
        names = public_names(model_names(index))
    except Exception as e:      # noqa: BLE001
        log(f"official names: {e!r}")
        LAGS.append("noms officiels des modèles non publiés")
        names = {}
    contexts = [x for x in (public_context_row(r) for r in CONTEXT_ROWS) if x]
    shown = {r["modele"] for r in rows + contexts}
    generated = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    public = {"schema": 1, "genere": generated,
              "configs": {c["id"]: c["libelle"] for c in CATALOG["configs"]},
              "tests": SUITES,
              "modeles": {k: v for k, v in names.items() if k in shown},
              "mesures": rows,
              "contextes": contexts}
    body = json.dumps(public, ensure_ascii=False)
    if not upload_r2(body):
        return False
    if url:
        try:
            served = get_json(f"{url}?v={int(time.time())}").get("genere")
        except (OSError, ValueError) as e:
            served = f"unreadable ({e})"
        if served != generated:
            log(f"public file: sent {generated}, the site serves {served}")
            return False
    log(f"public file: {len(rows)} rows out of {len(index)}, {generated}")
    return True


def ntfy_summary(night):
    """The night's summary on Ludo's phone: one line per model. Only on
    nights with measurements; a failed send is not a bench failure (Kuma
    is what says whether the bench ran)."""
    if not night or PLAN_ONLY:
        return
    groups = {}
    for r in night:
        if is_excluded(r.get("modele", "")):
            continue
        kind = ", contexte plein" if r.get("contexte") else ""
        key = (r["modele"].removeprefix("hf-") + kind, ENGINE_LABELS.get(r["moteur"], r["moteur"]), r["version"])
        groups.setdefault(key, []).append(r)
    lines = []
    for (model, engine, version), rs in groups.items():
        parts = []
        for r in sorted(rs, key=lambda r: (r["config"], r.get("contexte", 0))):
            cards = CARD_LABELS.get(r["config"], r["config"])
            if r.get("contexte"):
                cards += f" {r['contexte'] // 1024}k"
                if r.get("cache_kv") == "q8_0":
                    cards += " (cache 8 bits)"
            if r.get("statut") == "ok":
                q = r.get("qualite") or {}
                parts.append(f"{cards} {str(r.get('decode_jps')).replace('.', ',')} j/s" + "".join(
                    f", {label} {q[k]}" for k, label in SUITE_LABELS.items() if k in q))
            else:
                parts.append(f"{cards} : {STATUS_LABELS.get(r.get('statut'), r.get('statut'))}")
        lines.append(f"{model} ({engine} {version}) : " + " ; ".join(parts))
    if not lines:
        return
    notify(f"Banc d'essai : {len(lines)} modèle{'s' if len(lines) > 1 else ''} cette nuit", "\n".join(lines))


def notify(title, body):
    """One ntfy message. A failed send is not a bench failure."""
    url, token = os.environ.get("BANC_NTFY_URL"), os.environ.get("BANC_NTFY_TOKEN")
    if PLAN_ONLY:
        return
    if not url or not token:
        log(f"ntfy (no token): {title} | {body}")
        return
    req = urllib.request.Request(url, data=body.encode(), method="POST", headers={
        "Authorization": f"Bearer {token}", # An HTTP header is latin-1: ntfy decodes RFC 2047.
        "X-Title": "=?UTF-8?B?" + base64.b64encode(title.encode()).decode() + "?=",
        "X-Tags": "test_tube", "X-Priority": "low", "X-Click": "https://labodeludo.dev/banc/"})
    try:
        urllib.request.urlopen(req, timeout=15).read()
        log(f"ntfy: {title}")
    except OSError as e:
        log(f"ntfy failed (exit code unaffected): {e}")


def kuma_monitor(pause):
    """Pauses (or resumes) the Kuma monitor of the chat server on bob (BANC_KUMA_SONDE).
    A failed pause does not block the bench: at worst, a false alert. A
    failed resume would leave the monitor muted without anyone noticing: it
    turns monitor 87 red at night (MONITOR_MUTED). Returns True if all is well."""
    monitor = os.environ.get("BANC_KUMA_SONDE")
    if not monitor or PLAN_ONLY:
        return True
    action = "pause" if pause else "resume"
    try:
        from uptime_kuma_api import UptimeKumaApi
    except ImportError:
        log(f"uptime-kuma-api missing: no {action} of Kuma monitor {monitor}")
        return True        # same process: without the library, nothing was paused
    if not os.environ.get("KUMA_PASS"):
        log(f"Secret banc-kuma missing: no {action} of Kuma monitor {monitor}")
        return True
    url = os.environ.get("BANC_KUMA_URL", "http://uptime-kuma.kuma.svc")
    for attempt in range(1, 7):
        try:
            api = UptimeKumaApi(url, timeout=30)    # socket.io handshake is slow at times
            try:
                api.login(os.environ["KUMA_USER"], os.environ["KUMA_PASS"])
                (api.pause_monitor if pause else api.resume_monitor)(int(monitor))
            finally:
                api.disconnect()
            log(f"Kuma monitor {monitor}: {action} done")
            return True
        except Exception as e:      # noqa: BLE001 — socket.io raises anything
            log(f"Kuma monitor {monitor}, {action}, attempt {attempt}: {e}")
            time.sleep(5)
    return False


def push_kuma(code, message):
    """One beat per night to Kuma (monitor 87 « banc-modeles », 26 h):
    green even with nothing new, red on a failure; and a missing beat
    (Cronicle stopped, event disabled) turns it red on its own."""
    url = os.environ.get("BANC_KUMA_PUSH")
    if not url or PLAN_ONLY:
        return
    q = urllib.parse.urlencode({"status": "up" if code == 0 else "down", "msg": message[:200]})
    try:
        urllib.request.urlopen(f"{url}?{q}", timeout=10).read()
    except OSError as e:
        log(f"Kuma push failed (exit code unaffected): {e}")


if __name__ == "__main__":
    # activeDeadlineSeconds or a « delete job » send SIGTERM: we turn it into
    # a normal exit so the finally blocks (bob's resume, Kuma monitor) run.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        code = main()
        if MONITOR_MUTED[0]:
            code, SUMMARY[0] = 1, SUMMARY[0] + " ; sonde Kuma qwen4 (bob) restée EN PAUSE"
        if LAGS:
            code, SUMMARY[0] = 1, SUMMARY[0] + " ; " + " ; ".join(LAGS)
        push_kuma(code, SUMMARY[0])
    except BaseException as e:
        push_kuma(1, f"plantage : {e!r}" + (" ; sonde Kuma restée EN PAUSE" if MONITOR_MUTED[0] else ""))
        raise
    sys.exit(code)
