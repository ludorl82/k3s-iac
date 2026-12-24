#!/usr/bin/env python3
"""One decision model, measured on the node's CPU (a Job of veille_decision.py).

A decision model writes no text: llama-server gives it typed questions about
a « state » (POST /v1/systemone) and returns probabilities. This fetches the
model (the NAS first, then Hugging Face), serves it, asks every case of
decision-catalogue.json, and says what the lab wants to know before relying
on one: how often it is right, how long a decision takes, and whether its
confidence means anything.

The node keeps nothing: a model the catalogue keeps (« garder ») is copied to
the NAS, then every file under /cache/gguf goes, this run's and what an
interrupted run left. One line « DECISION-RESULTAT {json} ».

Env: DECISION_MODELE (the catalogue entry, JSON), DECISION_THREADS,
DECISION_MAX_GO (the NAS archive's cap). Standard library and banc.py only;
llama-server must be in the image (/app).
"""
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request

import banc

HERE = os.path.dirname(os.path.abspath(__file__))
THREADS = os.environ.get("DECISION_THREADS", "6")
URL = "http://127.0.0.1:8080"
LOG = "/tmp/serveur.log"


def log(msg):
    print(f"[decision] {msg}", flush=True)


def catalogue():
    with open(os.path.join(HERE, "decision-catalogue.json")) as f:
        return json.load(f)


def body(use, case):
    """The request for one case: one question, so the answers of a model that
    reads all the questions together do not lean on each other."""
    question = {"type": use["type"], "instructions": use["instructions"]}
    if use.get("criteria"):
        question["criteria"] = use["criteria"]
    return {"state": case["etat"], "questions": {"q": question}}


def read(use, answer):
    """(what the model answered, the probability it gave to that answer)."""
    if use["type"] == "noul":
        p = answer["noul"]
        return p >= 0.5, max(p, 1 - p)
    choice = answer["choice"]
    return choice, answer["probabilities"][choice]


def summarize(rows):
    """rows: (use id, right?, probability, seconds) → the figures per use and
    in all. « confiance » is the mean probability of the answers given: close
    to « juste » when the model knows what it does not know."""
    out = {}
    for name in sorted({r[0] for r in rows}) + ["tout"]:
        mine = [r for r in rows if name in (r[0], "tout")]
        right = [r for r in mine if r[1]]
        wrong = [r for r in mine if not r[1]]
        mean = lambda xs: round(statistics.mean(x[2] for x in xs), 3) if xs else None
        out[name] = {"cas": len(mine), "justes": len(right), "juste": round(len(right) / len(mine), 3),
                     "confiance": mean(mine), "confiance_juste": mean(right), "confiance_faux": mean(wrong),
                     "ms_median": round(statistics.median(r[3] for r in mine) * 1000)}
    return out


def post(payload, timeout=600):
    req = urllib.request.Request(f"{URL}/v1/systemone", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def fetch(repo, quant):
    """The model's files in the node's cache: (first file, bytes, where from).
    None when the repo has no such quantization."""
    files = banc.gguf_files(repo, quant)
    if not files:
        return None
    origin = "nas"
    for f in files:
        dest = f"{banc.CACHE}/gguf/{repo}/{f['path']}"
        if not (os.path.isdir(banc.ARCHIVE) and banc.from_archive(repo, f["path"], f["size"], dest)):
            banc.download(repo, f["path"], f["size"], dest)
            origin = "hf"
    return f"{banc.CACHE}/gguf/{repo}/{files[0]['path']}", sum(f["size"] for f in files), origin


def free_bytes():
    with open("/proc/meminfo") as f:
        return next(int(line.split()[1]) * 1024 for line in f if line.startswith("MemAvailable:"))


def serve(path):
    binary = shutil.which("llama-server") or "/app/llama-server"
    out = open(LOG, "w")
    server = subprocess.Popen([binary, "-m", path, "--host", "127.0.0.1", "--port", "8080", "-t", THREADS,
                               "-c", "4096", "-b", "2048", "-ub", "2048"], stdout=out, stderr=subprocess.STDOUT)
    start = time.time()
    while time.time() - start < 600:
        if server.poll() is not None:
            raise RuntimeError("le serveur est mort au chargement")
        try:
            with urllib.request.urlopen(f"{URL}/health", timeout=5) as r:
                if r.status == 200:
                    return server, time.time() - start
        except OSError:
            time.sleep(1)
    server.kill()
    raise RuntimeError("le serveur ne répond pas après 600 s")


def ask(uses):
    post(body(uses[0], uses[0]["cas"][0]))                    # warm-up, not timed
    rows, misses = [], []
    for use in uses:
        for case in use["cas"]:
            t = time.perf_counter()
            answer = post(body(use, case))["answers"]["q"]
            took = time.perf_counter() - t
            said, p = read(use, answer)
            rows.append((use["id"], said == case["attendu"], p, took))
            if said != case["attendu"]:
                misses.append({"usage": use["id"], "etat": case["etat"][:90], "attendu": case["attendu"],
                               "dit": said, "p": round(p, 3)})
    return {"usages": summarize(rows), "ratés": misses}


def tail(path, n=6):
    try:
        with open(path, errors="replace") as f:
            return [line.rstrip()[:240] for line in f.readlines()[-n:]]
    except OSError:
        return []


def sweep(root):
    """Empties the node's cache: nothing is read from it twice, the NAS is
    where a model is kept. Returns the bytes freed."""
    freed = banc.tree_size(root) if os.path.isdir(root) else 0
    shutil.rmtree(root, ignore_errors=True)
    return freed


def measure(model, uses):
    repo, quant = model["source"].rsplit(":", 1)
    out = {"modele": model["id"], "source": model["source"], "quant": quant, "fils": int(THREADS)}
    got = fetch(repo, quant)
    if not got:
        return {**out, "statut": "introuvable"}
    path, size, origin = got
    out.update(taille_go=round(size / 1e9, 2), origine=origin, memoire_libre_go=round(free_bytes() / 1e9, 1))
    # The weights are read into RAM once: a model larger than what is free
    # would swap the node, and a time measured there says nothing.
    if size + 2e9 > free_bytes():
        return {**out, "statut": "ne_rentre_pas"}
    server, load_s = serve(path)
    try:
        out.update(ask(uses), statut="ok", chargement_s=round(load_s, 1))
    finally:
        server.kill()
        server.wait()
    if model.get("garder") and os.path.isdir(banc.ARCHIVE):
        try:
            out["archives"] = banc.archive(banc.CACHE, banc.ARCHIVE, {repo}, float(os.environ.get("DECISION_MAX_GO", "0")))
        except (OSError, RuntimeError) as e:                  # measured all the same; the watch says it
            out["archive_erreur"] = str(e)[:200]
    return out


def main():
    model = json.loads(os.environ["DECISION_MODELE"])
    try:
        r = measure(model, catalogue()["questions"]["usages"])
    except Exception as e:
        r = {"modele": model["id"], "source": model.get("source"), "statut": "echec", "erreur": repr(e)[:300],
             "serveur": tail(LOG)}
    r["libere_go"] = round(sweep(f"{banc.CACHE}/gguf") / 1e9, 1)
    print("DECISION-RESULTAT " + json.dumps(r, ensure_ascii=False), flush=True)
    return 0 if r["statut"] != "echec" else 1


if __name__ == "__main__":
    sys.exit(main())
