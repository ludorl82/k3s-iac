#!/usr/bin/env python3
"""Cronicle events under git: export, compare.

This repo (k3s-iac cronicle/evenements/*.yaml, cronicle/categories.yaml) is the
source of truth for the events. Cronicle keeps its own copy in its S3 storage;
this tool says whether the two diverge. It never WRITES to Cronicle.

    cronicle-iac.py export  --dir D [--schedule S.json --categories C.json]
    cronicle-iac.py compare --dir D [--schedule S.json --categories C.json] [--kuma URL]
    cronicle-iac.py check-kustomization --dir D --kustomization K

The French names of the commands and of --dir (exporter, comparer,
verifier-kustomization, --dossier) are still accepted: the « Cronicle Drift
Check » event runs `comparer --dossier /iac`, and changing it means changing the
event in Cronicle too.

Without --schedule/--categories, the live state is read from Cronicle's storage
by its own tool (`node bin/storage-cli.js get`, read only): that is what the
« Cronicle Drift Check » event does, running in the pod with this directory
mounted at /iac by the `cronicle-iac` ConfigMap.

What is compared: every field of an event, except the metadata Cronicle rewrites
by itself (created, modified, username, api_key — the last one is the API key
that created the event: a secret, never exported). A null or missing field
counts as missing. The category is stored by its title.

No secret in the repo: a Kuma push token (`/api/push/<token>`) is replaced by
`/api/push/JETON-KUMA` on both sides before comparing. The real token stays in
the event, in Cronicle.

The Kuma message stays in French (alerts are read in French); everything
printed to the job log is in English.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
import urllib.parse
import urllib.request

import yaml

META = ("created", "modified", "username", "api_key")
ORDER = ("id", "title", "category", "enabled", "timing", "timezone", "target",
         "plugin", "timeout", "chain", "chain_error", "catch_up", "max_children",
         "retries", "notes", "params")
TOKEN = re.compile(r"(/api/push/)[A-Za-z0-9_-]+")
# The placeholder is stored in every event file of the repo: keep it as is.
PLACEHOLDER = r"\1JETON-KUMA"
STORAGE_CLI = "/opt/cronicle/bin/storage-cli.js"
EVENTS_DIR = "evenements"
EVENT_HEADER = ("# Cronicle event. THE SOURCE IS HERE: a change made in Cronicle's UI\n"
                "# without going through this file is drift, reported every day by\n"
                "# « Cronicle Drift Check » (cronicle/cronicle-iac.py). See cronicle/README.md.\n")
CATEGORIES_HEADER = "# Cronicle categories (source: this repo). See cronicle/README.md.\n"


def mask(v):
    if isinstance(v, str):
        return TOKEN.sub(PLACEHOLDER, v)
    if isinstance(v, list):
        return [mask(x) for x in v]
    if isinstance(v, dict):
        return {k: mask(x) for k, x in v.items()}
    return v


def normalize_event(e, cats):
    """An event as Cronicle returns it → the form stored in the repo."""
    out = {}
    for k, v in e.items():
        if k in META or v is None:
            continue
        if k == "category":
            v = cats.get(v, v)
        out[k] = mask(v)
    keys = [k for k in ORDER if k in out] + sorted(k for k in out if k not in ORDER)
    return {k: out[k] for k in keys}


def normalize_category(c):
    return {k: mask(v) for k, v in c.items() if k not in META and v is not None}


def slug(title):
    s = unicodedata.normalize("NFD", title.lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return s or "event"


# --- YAML: scripts as literal blocks, readable in a diff ------------------------
class Dumper(yaml.SafeDumper):
    pass


# CANONICAL form, which nixos-iac scripts/night/tables.py reads without PyYAML
# (the night runs python3 -I): one line per scalar (never folded), a multi-line
# text as a literal block |, a plain word bare, any other text in double quotes
# (valid JSON). `compare` checks that every file has kept this form.
BARE = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")
YAML_WORDS = {"y", "n", "yes", "no", "on", "off", "true", "false", "null", "~"}


def _str(d, s):
    if "\n" in s and not re.search(r"[ \t]\n|[ \t]$|\r|\t|^\s", s):
        return d.represent_scalar("tag:yaml.org,2002:str", s, style="|")
    if BARE.fullmatch(s) and s.lower() not in YAML_WORDS:
        return d.represent_scalar("tag:yaml.org,2002:str", s, style="")
    return d.represent_scalar("tag:yaml.org,2002:str", s, style='"')


Dumper.add_representer(str, _str)


def write_yaml(path, obj, header=""):
    with open(path, "w", encoding="utf-8") as f:
        f.write(header)
        f.write(yaml_text(obj))


def yaml_text(obj):
    return yaml.dump(obj, Dumper=Dumper, sort_keys=False, allow_unicode=True, width=1 << 30)


# --- the live state -------------------------------------------------------------
def read_storage_list(key):
    def get(k):
        # Into a FILE, not a pipe: storage-cli exits before flushing a pipe, and
        # the output stops at 64 KiB (truncated JSON, seen 2026-12-11).
        with tempfile.TemporaryFile("w+", encoding="utf-8") as out:
            r = subprocess.run(["node", STORAGE_CLI, "get", k], stdout=out,
                               stderr=subprocess.PIPE, text=True, timeout=120,
                               cwd=os.path.dirname(os.path.dirname(STORAGE_CLI)))
            if r.returncode != 0:
                raise RuntimeError(f"storage-cli get {k}: {r.stderr.strip()[:200]}")
            out.seek(0)
            return json.load(out)
    head = get(key)
    rows = []
    for p in range(head["first_page"], head["last_page"] + 1):
        rows += get(f"{key}/{p}").get("items") or []
    if len(rows) != head.get("length", len(rows)):
        raise RuntimeError(f"{key}: read {len(rows)}, {head.get('length')} announced")
    return rows


def read_live(args):
    if args.schedule:
        sched = json.load(open(args.schedule))
        cats = json.load(open(args.categories))
        sched = sched.get("rows", sched) if isinstance(sched, dict) else sched
        cats = cats.get("rows", cats) if isinstance(cats, dict) else cats
        return sched, cats
    return read_storage_list("global/schedule"), read_storage_list("global/categories")


def read_repo(directory):
    events, cats = {}, []
    ev_dir = os.path.join(directory, EVENTS_DIR)
    files = sorted(os.listdir(ev_dir)) if os.path.isdir(ev_dir) else sorted(
        f for f in os.listdir(directory) if f.endswith(".yaml") and f != "categories.yaml")
    base = ev_dir if os.path.isdir(ev_dir) else directory
    for f in files:
        if not f.endswith(".yaml"):
            continue
        text = open(os.path.join(base, f), encoding="utf-8").read()
        e = yaml.safe_load(text)
        body = "".join(l for l in text.splitlines(True) if not l.startswith("#"))
        if isinstance(e, dict) and body != yaml_text(e):
            raise RuntimeError(f"{f}: not in canonical form (run `export` again, or see README)")
        if not isinstance(e, dict) or "id" not in e:
            raise RuntimeError(f"{f}: not an event (no id field)")
        if e["id"] in events:
            raise RuntimeError(f"{f}: duplicate id {e['id']}")
        e["_file"] = f
        events[e["id"]] = e
    pc = os.path.join(directory, "categories.yaml")
    if os.path.exists(pc):
        cats = yaml.safe_load(open(pc, encoding="utf-8")) or []
    return events, cats


# --- commands -------------------------------------------------------------------
def export(args):
    sched, cats = read_live(args)
    titles = {c["id"]: c["title"] for c in cats}
    ev_dir = os.path.join(args.dir, EVENTS_DIR)
    os.makedirs(ev_dir, exist_ok=True)
    taken = set()
    for e in sorted(sched, key=lambda x: x["title"].lower()):
        n = slug(e["title"])
        while n in taken:
            n += "-" + e["id"][-4:]
        taken.add(n)
        write_yaml(os.path.join(ev_dir, n + ".yaml"), normalize_event(e, titles), EVENT_HEADER)
    write_yaml(os.path.join(args.dir, "categories.yaml"),
               [normalize_category(c) for c in sorted(cats, key=lambda c: c["id"])],
               CATEGORIES_HEADER)
    print(f"exported: {len(sched)} events, {len(cats)} categories")


def differences(repo, live, cats_repo, cats_live):
    """The drifts, as (kind, title, id, field) tuples; see describe()."""
    titles = {c["id"]: c["title"] for c in cats_live}
    alive = {e["id"]: normalize_event(e, titles) for e in live}
    found = []
    for i, e in sorted(repo.items()):
        e = {k: v for k, v in e.items() if k != "_file"}
        if i not in alive:
            found.append(("missing-live", e.get("title"), i, None))
            continue
        v = alive[i]
        for k in sorted(set(e) | set(v)):
            if e.get(k) != v.get(k):
                found.append(("field", e.get("title"), i, k))
    for i, v in sorted(alive.items()):
        if i not in repo:
            found.append(("missing-repo", v.get("title"), i, None))
    cr = {c["id"]: c for c in cats_repo}
    cl = {c["id"]: normalize_category(c) for c in cats_live}
    for i in sorted(set(cr) | set(cl)):
        if cr.get(i) != cl.get(i):
            found.append(("category", (cr.get(i) or cl.get(i)).get("title"), i, None))
    return found


def describe(d, french=False):
    kind, title, i, field = d
    if french:  # for Kuma, read on the phone
        return {"missing-live": f"absent de Cronicle : {title} ({i})",
                "field": f"{title} ({i}) : champ {field} diffère",
                "missing-repo": f"absent du dépôt : {title} ({i})",
                "category": f"catégorie {i} diffère ({title})"}[kind]
    return {"missing-live": f"not in Cronicle: {title} ({i})",
            "field": f"{title} ({i}): field {field} differs",
            "missing-repo": f"not in the repo: {title} ({i})",
            "category": f"category {i} differs ({title})"}[kind]


def kuma(url, ok, msg):
    if not url:
        return
    q = urllib.parse.urlencode({"status": "up" if ok else "down", "msg": msg[:250], "ping": ""})
    try:
        urllib.request.urlopen(url + ("&" if "?" in url else "?") + q, timeout=20).read()
    except Exception as ex:  # the probe goes quiet: Kuma turns red on its own
        print(f"kuma: push failed ({ex})", file=sys.stderr)


def compare(args):
    try:
        repo, cats_repo = read_repo(args.dir)
        live, cats_live = read_live(args)
    except Exception as ex:
        print(f"cronicle-iac: cannot read: {ex}")
        kuma(args.kuma, False, f"lecture impossible : {ex}")
        return 2
    found = differences(repo, live, cats_repo, cats_live)
    for d in found:
        print(describe(d))
    if found:
        kuma(args.kuma, False, f"{len(found)} dérive(s) : "
             + " ; ".join(describe(d, french=True) for d in found[:4]))
        return 1
    print(f"identical: {len(repo)} events, {len(cats_repo)} categories")
    kuma(args.kuma, True, f"identiques : {len(repo)} événements")
    return 0


def check_kustomization(args):
    k = yaml.safe_load(open(args.kustomization, encoding="utf-8"))
    listed = set()
    for g in k.get("configMapGenerator") or []:
        if g.get("name") == "cronicle-iac":
            listed |= {f.split("=", 1)[-1] for f in g.get("files") or []}
    wanted = {os.path.join(EVENTS_DIR, f) for f in os.listdir(os.path.join(args.dir, EVENTS_DIR))
              if f.endswith(".yaml")} | {"categories.yaml", "cronicle-iac.py"}
    missing, extra = sorted(wanted - listed), sorted(listed - wanted)
    for f in missing:
        print(f"kustomization.yaml: {f} is not in the cronicle-iac ConfigMap")
    for f in extra:
        print(f"kustomization.yaml: {f} is listed but does not exist")
    return 1 if missing or extra else 0


COMMANDS = {"export": export, "compare": compare, "check-kustomization": check_kustomization}
FRENCH = {"exporter": "export", "comparer": "compare",
          "verifier-kustomization": "check-kustomization"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=tuple(COMMANDS) + tuple(FRENCH))
    p.add_argument("--dir", "--dossier", dest="dir", required=True)
    p.add_argument("--schedule")
    p.add_argument("--categories")
    p.add_argument("--kuma")
    p.add_argument("--kustomization")
    a = p.parse_args()
    if bool(a.schedule) != bool(a.categories):
        p.error("--schedule and --categories go together")
    return COMMANDS[FRENCH.get(a.command, a.command)](a) or 0


if __name__ == "__main__":
    sys.exit(main())
