#!/usr/bin/env python3
"""Proof of concept: decision models on the lab's own questions.

A decision model writes no text: llama-server gives it typed questions about
a « state » (POST /v1/systemone) and returns probabilities. This script
serves each model of decision-questions.json in turn, asks every case of
every use, and prints what the lab would want to know before relying on one:
how often it is right, how long a decision takes, and whether its confidence
means anything.

By hand, on CPU, away from bob's cards (README, « Decision models »). One
line « DECISION-RESULTAT {json} » per model, then a table.
Standard library only; llama-server must be in the image (/app).
"""
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("DECISION_WORK", "/w")
THREADS = os.environ.get("DECISION_THREADS", "6")
URL = "http://127.0.0.1:8080"


def log(msg):
    print(f"[decision] {msg}", flush=True)


def catalogue():
    text = os.environ.get("DECISION_QUESTIONS")
    if text:
        return json.loads(text)
    with open(os.path.join(HERE, "decision-questions.json")) as f:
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


def post(payload, timeout=300):
    req = urllib.request.Request(f"{URL}/v1/systemone", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def download(model):
    dest = os.path.join(WORK, model["fichier"])
    if not os.path.exists(dest):
        url = f"https://huggingface.co/{model['depot']}/resolve/{model.get('revision', 'main')}/{model['fichier']}"
        log(f"download {url}")
        with urllib.request.urlopen(url, timeout=60) as r, open(dest + ".part", "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        os.rename(dest + ".part", dest)
    return dest


def serve(path):
    binary = shutil.which("llama-server") or "/app/llama-server"
    out = open(os.path.join(WORK, "serveur.log"), "w")
    server = subprocess.Popen([binary, "-m", path, "--host", "127.0.0.1", "--port", "8080", "-t", THREADS,
                               "-c", "4096", "-b", "2048", "-ub", "2048"], stdout=out, stderr=subprocess.STDOUT)
    start = time.time()
    while time.time() - start < 300:
        if server.poll() is not None:
            raise RuntimeError("le serveur est mort au chargement")
        try:
            with urllib.request.urlopen(f"{URL}/health", timeout=5) as r:
                if r.status == 200:
                    return server, time.time() - start
        except OSError:
            time.sleep(1)
    server.kill()
    raise RuntimeError("le serveur ne répond pas après 300 s")


def measure(model, uses):
    path = download(model)
    server, load_s = serve(path)
    try:
        post(body(uses[0], uses[0]["cas"][0]))                # warm-up, not timed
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
        return {"statut": "ok", "taille_go": round(os.path.getsize(path) / 1e9, 2), "chargement_s": round(load_s, 1),
                "fils": int(THREADS), "usages": summarize(rows), "ratés": misses}
    finally:
        server.kill()
        server.wait()


def tail(path, n=6):
    try:
        with open(path, errors="replace") as f:
            return [line.rstrip()[:240] for line in f.readlines()[-n:]]
    except OSError:
        return []


def main():
    cat = catalogue()
    os.makedirs(WORK, exist_ok=True)
    results = {}
    for model in cat["modeles"]:
        try:
            r = measure(model, cat["usages"])
        except Exception as e:                                # one model must not stop the others
            r = {"statut": "echec", "erreur": repr(e)[:300], "serveur": tail(os.path.join(WORK, "serveur.log"))}
        results[model["id"]] = r
        print("DECISION-RESULTAT " + json.dumps({"modele": model["id"], **r}, ensure_ascii=False), flush=True)
        try:
            os.remove(os.path.join(WORK, model["fichier"]))  # the disk is the node's
        except OSError:
            pass
    names = [u["id"] for u in cat["usages"]] + ["tout"]
    print(f"{'modèle':<16}" + "".join(f"{n:>14}" for n in names) + f"{'ms/décision':>14}{'confiance':>11}")
    for name, r in results.items():
        if r["statut"] != "ok":
            print(f"{name:<16} {r['statut']}: {r.get('erreur', '')[:100]}")
            continue
        u = r["usages"]
        print(f"{name:<16}" + "".join(f"{u[n]['justes']:>10}/{u[n]['cas']:<3}" for n in names)
              + f"{u['tout']['ms_median']:>14}{u['tout']['confiance']:>11}")
    return 0 if any(r["statut"] == "ok" for r in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
