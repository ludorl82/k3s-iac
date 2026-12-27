#!/usr/bin/env python3
"""The bench script: always the same one, for every measurement.

Runs in the « banc » container of a disposable Job created by veille.py, next
to the server under test (llama.cpp, container « serveur », a native
sidecar). Standard library only: the image is python:3.13-slim.

Two modes (BANC_MODE):
  prefetch  downloads the model into bob's cache (/cache), WITHOUT a GPU,
            while the host's chat server is still answering the site;
  mesure    tokens per second, time to first token, video memory,
            then the quality suites (/banc/test-*.json).

The result comes out on ONE line « BANC-RESULTAT {json} », which veille.py
reads from the pod log. This script has no AWS credentials.

Strings that end up in the result (statuses, error texts, prompts) stay in
French on purpose: they are stored in S3 and read by the site.
"""
import glob
import json
import os
import re
import shutil
import statistics
import struct
import subprocess
import threading
import time
import urllib.error
import urllib.request

SOURCE = os.environ.get("BANC_SOURCE", "")   # unsloth/X-GGUF:Q4_K_M | X-GGUF:Q4_K_M|Q8_0
URL = os.environ.get("BANC_URL", "")
CACHE = "/cache"
ARCHIVE = "/archive"       # the NAS copy; mounted only when the NAS answers
PARAMS = json.loads(os.environ.get("BANC_PARAMS", "{}"))
CONTEXT = int(PARAMS.get("contexte", 8192))
REPETITIONS = int(PARAMS.get("repetitions", 3))
TOKENS = int(PARAMS.get("jetons_generes", 256))
MAX_SIZE_GB = float(PARAMS.get("taille_max_go", 32))
MIN_FREE_GB = float(PARAMS.get("libre_min_go", 0))
START = time.time()
# The Job is killed at `minutes`, and a killed Job loses everything, speed
# included. The suites stop 5 minutes before: room for the demonstration.
QUALITY_END = START + float(PARAMS.get("minutes", 20)) * 60 - 300


def log(msg):
    print(f"[banc {time.time() - START:7.1f}s] {msg}", flush=True)


def result(**fields):
    print("BANC-RESULTAT " + json.dumps(fields, ensure_ascii=False), flush=True)


def http(method, url, body=None, timeout=60, headers=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


# --------------------------------------------------------------------------
# Download (prefetch mode)
# --------------------------------------------------------------------------

# Companion files that carry a quantization in their name without being the
# model: image projectors, and the small draft models of speculative decoding.
# On 2026-12-22 the bench loaded dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf (1.9 GB)
# instead of the 30B, and published « does not fit ».
COMPANION = re.compile(r"mmproj|(^|/)(mtp|dflash|draft|eagle\d*)[-_./]", re.I)


def max_context(repo):
    """The longest context the model was made for, as Hugging Face reads it in
    the GGUF header. None = unknown: the run itself will tell."""
    try:
        info = http("GET", f"https://huggingface.co/api/models/{repo}?expand[]=gguf")
        return int((info.get("gguf") or {}).get("context_length") or 0) or None
    except (OSError, ValueError) as e:
        log(f"maximum context of {repo} unknown: {e}")
        return None


def gguf_files(repo, quant):
    """The files of the Hugging Face repo that carry the requested
    quantization (a single file, or every part of a split GGUF). The
    shortest name wins: « Q4_K_M » prefers X-Q4_K_M over X-UD-Q4_K_M."""
    tree = http("GET", f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true")
    pattern = re.compile(rf"[-_.]{re.escape(quant)}(-\d{{5}}-of-\d{{5}})?\.gguf$", re.I)
    found = [f for f in tree if f.get("type") == "file" and pattern.search(f["path"])
             and not COMPANION.search(f["path"])]
    if not found:
        return []
    groups = {}
    for f in found:
        key = re.sub(r"-\d{5}-of-\d{5}", "", f["path"])
        groups.setdefault(key, []).append(f)
    best = min(groups, key=len)
    return sorted(groups[best], key=lambda f: f["path"])


# The n-gram (Engram) table, or Gemma's per-layer embeddings: one tensor, the
# same name for every architecture in llama.cpp. Rows are looked up from RAM, it
# never has to be on a card. In its own GGUF file or not, depending on the repo.
RAM_TABLE = re.compile(r"^per_layer_token_embd\.")
GGUF_SCALARS = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def table_bytes(f, size):
    """Bytes of the RAM table in one GGUF file of `size` bytes. Reads the
    header only, front to back, from anything with read()."""
    def take(n):
        parts = []
        while n:
            if not (chunk := f.read(min(n, 1 << 20))):
                raise ValueError("en-tête GGUF tronqué")
            parts.append(chunk)
            n -= len(chunk)
        return b"".join(parts)

    def number(fmt):
        return struct.unpack("<" + fmt, take(struct.calcsize(fmt)))[0]

    def skip(kind):
        if kind == 8:
            take(number("Q"))
        elif kind == 9:
            inner, count = number("I"), number("Q")
            if inner in GGUF_SCALARS:
                take(GGUF_SCALARS[inner] * count)
            else:
                for _ in range(count):
                    skip(inner)
        elif kind in GGUF_SCALARS:
            take(GGUF_SCALARS[kind])
        else:
            raise ValueError(f"type GGUF inconnu : {kind}")

    if take(4) != b"GGUF" or number("I") not in (2, 3):
        raise ValueError("pas un GGUF v2 ou v3")
    tensors, keys = number("Q"), number("Q")
    for _ in range(keys):
        take(number("Q"))
        skip(number("I"))
    places = []
    for _ in range(tensors):
        name = take(number("Q")).decode("utf-8", "replace")
        take(8 * number("I"))                  # the shape
        number("I")                            # the type
        places.append((number("Q"), name))
    # A tensor ends where the next one starts, the last one at the end of the
    # file. The offsets count from the end of the header, a few MB at most:
    # ignored for the last one, never more than the file.
    places.sort()
    ends = [start for start, _ in places[1:]] + [size]
    return sum(end - start for (start, name), end in zip(places, ends) if RAM_TABLE.match(name))


def weigh(repo, quant, max_bytes):
    """(bytes for the cards, bytes for the RAM table) of a quantization, before
    any download; None when the repo does not have it. Over `max_bytes` in all,
    the headers are not read: everything counts for the cards."""
    files = gguf_files(repo, quant)
    if not files:
        return None
    total, table = sum(f["size"] for f in files), 0
    if total <= max_bytes:
        for f in files:
            with urllib.request.urlopen(f"https://huggingface.co/{repo}/resolve/main/{f['path']}", timeout=60) as r:
                table += table_bytes(r, f["size"])
    return total - table, table


def download(repo, path, size, dest):
    if os.path.exists(dest) and os.path.getsize(dest) == size:
        log(f"already cached: {path}")
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    partial = dest + ".part"
    already = os.path.getsize(partial) if os.path.exists(partial) else 0
    req = urllib.request.Request(f"https://huggingface.co/{repo}/resolve/main/{path}",
                                 headers={"Range": f"bytes={already}-"} if already else {})
    log(f"downloading {path} ({size / 1e9:.1f} GB, resuming at {already / 1e9:.1f})")
    with urllib.request.urlopen(req, timeout=120) as r, open(partial, "ab" if already else "wb") as f:
        if already and r.status != 206:   # no resume support: start over
            f.seek(0)
            f.truncate()
        while chunk := r.read(8 << 20):
            f.write(chunk)
    if os.path.getsize(partial) != size:
        raise RuntimeError(f"taille inattendue pour {path}")
    os.replace(partial, dest)


def from_archive(repo, path, size, dest):
    """Copies a file from the NAS. False = not there, not whole, or the NAS
    failed on the way: Hugging Face is next."""
    src = f"{ARCHIVE}/gguf/{repo}/{path}"
    partial = dest + ".nas.part"       # never the file a download resumes
    try:
        if os.path.getsize(src) != size:
            log(f"NAS copy of {path} has another size, ignored")
            return False
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        t = time.time()
        shutil.copyfile(src, partial)
        if os.path.getsize(partial) != size:
            raise OSError("copie incomplète")
        os.replace(partial, dest)
        log(f"copied {path} from the NAS ({size / 1e9:.1f} GB, {size / 1e6 / max(time.time() - t, .001):.0f} MB/s)")
        return True
    except FileNotFoundError:
        return False
    except OSError as e:
        log(f"NAS copy of {path} failed: {e}")
        if os.path.exists(partial):
            os.remove(partial)
        return False


def fetch(repo, path, size, dest):
    """bob's cache, then the NAS, then Hugging Face."""
    cached = os.path.exists(dest) and os.path.getsize(dest) == size
    if cached or not from_archive(repo, path, size, dest):
        download(repo, path, size, dest)


def check_room(to_download):
    """Refuses a download that would leave less than MIN_FREE_GB: a full disk
    on bob costs far more than a night without a measurement."""
    left = (shutil.disk_usage(CACHE).free - to_download) / 1e9
    if left < MIN_FREE_GB:
        raise RuntimeError(f"disque plein : il resterait {left:.0f} Go, minimum {MIN_FREE_GB:.0f}")


def prefetch():
    # « Q4_K_M|Q8_0 »: the first quantization present wins. Some repos
    # (ggml-org) only publish Q8_0 and BF16 for small models.
    repo, quants = SOURCE.rsplit(":", 1)
    for quant in quants.split("|"):
        if files := gguf_files(repo, quant):
            break
    else:
        return result(statut="introuvable", detail=f"aucun GGUF {quants} dans {repo}")
    size = sum(f.get("size", 0) for f in files)
    if PARAMS.get("rempli") and (top := max_context(repo)) and top < CONTEXT:
        return result(statut="contexte_trop_grand", quant=quant, taille_go=round(size / 1e9, 1), contexte_max=top)
    if size / 1e9 > MAX_SIZE_GB:
        return result(statut="trop_gros", quant=quant, taille_go=round(size / 1e9, 1))
    base = f"{CACHE}/gguf/{repo}"
    missing = sum(f["size"] for f in files if not os.path.exists(f"{base}/{f['path']}"))
    if missing:
        check_room(missing)
    for f in files:
        fetch(repo, f["path"], f["size"], f"{CACHE}/gguf/{repo}/{f['path']}")
    result(statut="ok", quant=quant, taille_go=round(size / 1e9, 1),
           fichier=f"gguf/{repo}/{files[0]['path']}")


# --------------------------------------------------------------------------
# The cache: cleanup and archive (cache modes, no GPU, no server)
# --------------------------------------------------------------------------

def tree_size(path):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, names in os.walk(path) for f in names)


def newest(path):
    """The most recent download in a repo's directory."""
    return max([os.path.getmtime(os.path.join(d, f)) for d, _, names in os.walk(path) for f in names]
               or [os.path.getmtime(path)])


def cleanup(root, keep, days, now=None):
    """Deletes the GGUF repos the catalogue does not name, `days` after their
    last download: a discovered model is measured once and never read again.
    Only ever looks at gguf/<owner>/<repo>."""
    if not keep:
        raise RuntimeError("liste des modèles à garder vide : ménage refusé")
    now = now or time.time()
    gone, freed = [], 0
    for path in sorted(glob.glob(f"{root}/gguf/*/*")):
        repo = os.path.relpath(path, f"{root}/gguf")
        if os.path.islink(path) or not os.path.isdir(path) or repo in keep:
            continue
        age = (now - newest(path)) / 86400
        if age < days:
            continue
        size = tree_size(path)
        shutil.rmtree(path)
        log(f"deleted {repo} ({size / 1e9:.1f} GB, {age:.0f} days)")
        gone.append(repo)
        freed += size
    return gone, round(freed / 1e9, 1)


def of_quant(quant):
    """Matches the files of one quantization, split or not."""
    return re.compile(rf"[-_.]{re.escape(quant)}(-\d{{5}}-of-\d{{5}})?\.gguf$", re.I)


def drop_measured(root, one_offs):
    """Deletes the files of the one-off models already measured (« repo:quant »).
    Only that quantization: the repo may also hold a model the bench keeps."""
    gone, freed = [], 0
    for source in one_offs:
        repo, quant = source.rsplit(":", 1)
        pattern = of_quant(quant)
        for d, _, names in os.walk(f"{root}/gguf/{repo}"):
            for name in sorted(names):
                path = os.path.join(d, name)
                if not pattern.search(name):
                    continue
                size = os.path.getsize(path)
                os.remove(path)
                log(f"deleted {repo}/{name} ({size / 1e9:.1f} GB, measured)")
                gone.append(name)
                freed += size
    return gone, round(freed / 1e9, 1)


def archive(root, dest, keep, max_gb, one_offs=()):
    """Copies the catalogue's GGUF files to the NAS, once each: all of a named
    repo, only the measured quantization of a one-off (« repo:quant »). Never
    deletes there; stops at max_gb, the volume is shared with Frigate."""
    used, copied = tree_size(dest), []
    wanted = [(repo, None) for repo in sorted(keep)]
    wanted += [(s.rsplit(":", 1)[0], of_quant(s.rsplit(":", 1)[1])) for s in sorted(one_offs)]
    for repo, pattern in wanted:
        for d, _, names in os.walk(f"{root}/gguf/{repo}"):
            for name in sorted(names):
                if pattern and not pattern.search(name):
                    continue
                src = os.path.join(d, name)
                out = os.path.join(dest, os.path.relpath(src, root))
                size = os.path.getsize(src)
                if name.endswith(".part") or (os.path.exists(out) and os.path.getsize(out) == size):
                    continue
                if (used + size) / 1e9 > max_gb:
                    raise RuntimeError(f"archive pleine : {used / 1e9:.0f} Go sur {max_gb:.0f}")
                os.makedirs(os.path.dirname(out), exist_ok=True)
                shutil.copyfile(src, out + ".part")
                if os.path.getsize(out + ".part") != size:
                    raise RuntimeError(f"copie incomplète : {name}")
                os.replace(out + ".part", out)
                log(f"archived {os.path.relpath(src, root)} ({size / 1e9:.1f} GB)")
                used += size
                copied.append(name)
    return copied


def cache_mode(mode):
    keep = set(PARAMS["garder"])
    if mode == "menage":
        gone, freed = cleanup(CACHE, keep, float(PARAMS["jours"]))
        files, more = drop_measured(CACHE, PARAMS.get("mesures", []))
        return result(statut="ok", supprimes=gone + files, libere_go=round(freed + more, 1),
                      libre_go=round(shutil.disk_usage(CACHE).free / 1e9))
    return result(statut="ok", archives=archive(CACHE, ARCHIVE, keep, float(PARAMS["max_go"]),
                                                PARAMS.get("ponctuels", [])))


# --------------------------------------------------------------------------
# Server and video memory
# --------------------------------------------------------------------------

class DoesNotFit(RuntimeError):
    pass


def wait_for_server(timeout):
    """Ready = /health 200. llama.cpp loads the model BEFORE answering 200: so
    this delay is the load time.

    A llama.cpp that runs out of memory dies in 1 to 2 s and Kubernetes
    restarts it with a doubling back-off (10, 20, 40, 80 s…). Each restart
    answers 503 for a moment: resetting the wait on every 503 cost the 27B
    almost 5 min on one card (2026-10-31). So we count deaths while
    loading: two deaths, or 90 s since the first without ever answering
    200, and it is a failure. A model that fits never dies."""
    seen_loading, loading = False, False
    deaths, first_death = 0, None
    deadline = time.time() + timeout
    while time.time() < deadline:
        # Never reachable: llama.cpp can also die BEFORE opening its port
        # (first run, 2026-10-29: 7 min lost). veille.py reads the server
        # log and tells whether it was memory (ne_rentre_pas) or a real
        # failure.
        if not seen_loading and time.time() - START > 120:
            raise RuntimeError("serveur jamais joignable en 120 s")
        try:
            with urllib.request.urlopen(URL + "/health", timeout=5) as r:
                if r.status == 200:
                    return time.time() - START
        except urllib.error.HTTPError:          # 503 « Loading model »
            seen_loading = loading = True
        except OSError:
            if loading:                         # it was loading, it no longer answers: dead
                loading = False
                deaths += 1
                first_death = first_death or time.time()
                log(f"server died while loading ({deaths})")
            if deaths >= 2 or (first_death and time.time() - first_death > 90):
                raise DoesNotFit(f"le serveur est mort {deaths} fois pendant le chargement (mémoire vidéo ?)")
        time.sleep(0.5)                         # a restart only answers 503 for a moment
    raise RuntimeError(f"serveur pas prêt après {timeout} s")


def vram():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total",
                          "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=20).stdout
    cards = {}
    for line in out.strip().splitlines():
        i, uuid, used, total = (x.strip() for x in line.split(","))
        cards[i] = (int(used), int(total), uuid)
    return cards


class Sampler(threading.Thread):
    """Peak video memory per card, read every second."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak, self.total, self.uuid, self.active = {}, {}, {}, True

    def run(self):
        while self.active:
            try:
                for i, (used, total, uuid) in vram().items():
                    self.peak[i] = max(self.peak.get(i, 0), used)
                    self.total[i] = total
                    self.uuid[i] = uuid
            except Exception:
                pass
            time.sleep(1)


# --------------------------------------------------------------------------
# Requests to the model (OpenAI-compatible API)
# --------------------------------------------------------------------------

def model_name():
    return "banc"


def stream(messages, max_tokens, timeout=600):
    """One streamed request. Returns (time to first token, total duration,
    prompt tokens, generated tokens). The first token also counts reasoning
    (reasoning_content): that is when the model starts answering."""
    body = {"model": model_name(), "messages": messages, "max_tokens": max_tokens,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(f"{URL}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    first, chunks, usage = None, 0, {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            evt = json.loads(line[5:])
            usage = evt.get("usage") or usage
            for choice in evt.get("choices") or []:
                d = choice.get("delta") or {}
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                    first = first or time.time()
                    chunks += 1
    end = time.time()
    return (first or end) - t0, end - t0, usage.get("prompt_tokens", 0), \
        usage.get("completion_tokens", chunks), (end - (first or end))


LONG_TEXT = (
    "Le labo de Ludo est un petit centre de données maison : un routeur pfSense, "
    "un commutateur, une grappe Kubernetes k3s sur une dizaine de machines, un NAS "
    "QNAP, un onduleur, et bob, la machine aux trois cartes graphiques qui fait "
    "tourner les modèles de langage du site. Chaque changement passe par un dépôt "
    "git et une revue avant d'être déployé, et chaque panne finit en article. ")


def performance():
    short, long_ = [], []
    for n in range(REPETITIONS):
        ttft, total, _, tokens, decode = stream(
            [{"role": "user", "content": "Raconte l'histoire du hockey au Québec en environ 200 mots."}],
            TOKENS)
        short.append({"ttft_s": round(ttft, 3), "jetons": tokens,
                      "decode_jps": round((tokens - 1) / decode, 1) if decode > 0 and tokens > 1 else None})
        # A different prefix every time: otherwise the server's prompt cache
        # makes the second pass free and the number means nothing.
        long_prompt = f"Passe {n} du {time.time()}.\n" + LONG_TEXT * 40 + "\nRésume ce texte en une phrase."
        ttft, total, prompt, _, _ = stream([{"role": "user", "content": long_prompt}], 16)
        long_.append({"ttft_s": round(ttft, 3), "jetons_prompt": prompt,
                      "prefill_jps": round(prompt / ttft, 1) if ttft > 0 and prompt else None})
        log(f"pass {n}: {short[-1]} {long_[-1]}")

    def med(items, key):
        v = [x[key] for x in items if x[key] is not None]
        return round(statistics.median(v), 3) if v else None

    return {"ttft_court_s": med(short, "ttft_s"), "decode_jps": med(short, "decode_jps"),
            "ttft_long_s": med(long_, "ttft_s"), "prefill_jps": med(long_, "prefill_jps"),
            "jetons_prompt_long": med(long_, "jetons_prompt"),
            "passes": {"courtes": short, "longues": long_}}


def filled_performance():
    """Speeds with the context nearly full, whatever its size: the prompt takes
    all of it but room for the answer. An empty 128k context costs memory only;
    a full one is also slower to read and to write from. Up to REPETITIONS
    passes, as many as the Job's time allows: one can take minutes."""
    sample = 10
    counted = len(http("POST", f"{URL}/tokenize", {"content": LONG_TEXT * sample})["tokens"])
    paragraphs = (CONTEXT - TOKENS - 512) * sample // counted
    end = START + float(PARAMS.get("minutes", 20)) * 60 - 60
    passes, longest = [], 0
    while len(passes) < REPETITIONS and (not passes or time.time() + 1.2 * longest < end):
        t = time.time()
        # The date first: nothing of the previous pass can be reused.
        text = f"Passe {len(passes)} du {t}.\n" + LONG_TEXT * paragraphs
        ttft, _, prompt, tokens, decode = stream(
            [{"role": "user", "content": text + "\nRaconte l'histoire du hockey au Québec en environ 200 mots."}],
            TOKENS, timeout=max(60, end - t))
        if prompt < 0.8 * CONTEXT:
            raise RuntimeError(f"contexte pas rempli : {prompt} jetons sur {CONTEXT}")
        longest = max(longest, time.time() - t)
        passes.append({"ttft_s": round(ttft, 3), "jetons_prompt": prompt, "jetons": tokens,
                       "prefill_jps": round(prompt / ttft, 1) if ttft > 0 else None,
                       "decode_jps": round((tokens - 1) / decode, 1) if decode > 0 and tokens > 1 else None})
        log(f"pass {len(passes)}: {passes[-1]}")

    def med(key):
        v = [p[key] for p in passes if p[key] is not None]
        return round(statistics.median(v), 3) if v else None

    return {"ttft_plein_s": med("ttft_s"), "decode_jps": med("decode_jps"), "prefill_jps": med("prefill_jps"),
            "jetons_prompt": med("jetons_prompt"), "passes": passes}


class OutOfTime(Exception):
    """The suites' time is up: the current suite gets no score."""


def ask(messages, tools=None):
    left = QUALITY_END - time.time()
    if left <= 0:
        raise OutOfTime
    body = {"model": model_name(), "messages": messages, "temperature": 0, "max_tokens": 2048}
    if tools:
        body["tools"] = tools
    try:
        resp = http("POST", f"{URL}/v1/chat/completions", body, timeout=min(300, left))
    except urllib.error.HTTPError:
        raise
    except OSError:
        if time.time() >= QUALITY_END:
            raise OutOfTime from None
        raise
    return resp["choices"][0]["message"]


def strip_thinking(text):
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


# --------------------------------------------------------------------------
# Quality suites. One type = one function; one suite = one test-*.json.
# Planned: « paires » (QFrBLiMP minimal pairs, by likelihood),
# « diagramme » (the lab's architecture diagram).
# --------------------------------------------------------------------------

def check_qa(expected, answer):
    r = answer.casefold()
    if "nombre" in expected:
        numbers = [float(x.replace(",", ".")) for x in re.findall(r"-?\d+(?:[.,]\d+)?", answer.replace(" ", "").replace(" ", ""))]
        return float(expected["nombre"]) in numbers
    if "contient_un" in expected:
        return any(m.casefold() in r for m in expected["contient_un"])
    if "contient_tous" in expected:
        return all(m.casefold() in r for m in expected["contient_tous"])
    if "regex" in expected:
        return re.search(expected["regex"], answer, re.I) is not None
    if "json_egal" in expected:
        m = re.search(r"\{.*\}", answer, re.S)
        try:
            return m is not None and json.loads(m.group(0)) == expected["json_egal"]
        except ValueError:
            return False
    raise ValueError(f"vérification inconnue : {expected}")


def suite_qa(suite):
    cases = []
    for c in suite["cas"]:
        messages = [{"role": "system", "content": suite["consigne"]}] if suite.get("consigne") else []
        t = time.time()
        try:
            answer = strip_thinking(ask(messages + [{"role": "user", "content": c["question"]}]).get("content"))
            ok = check_qa(c["attendu"], answer)
        except OutOfTime:
            raise
        except Exception as e:
            answer, ok = f"ERREUR {e}", False
        cases.append({"id": c["id"], "ok": ok, "duree_s": round(time.time() - t, 2), "reponse": answer[:300]})
    return cases


def check_calls(exp, calls):
    """calls: [(name, arguments as JSON text)], every turn of the case.

    Old form (outils-ha): `appel` + `arguments_contiennent`, or `aucun_appel`.
    New form (outils-mcp), each key optional:
    - `appels`: steps in order, each {nom: [accepted names],
      arguments_contiennent: [regex]}; each step must match a call that comes
      after the call of the previous step;
    - `interdits`: names never to call;
    - `arguments_excluent`: {name: [regex]}, no call of that name may match.
    Returns (ok, reason)."""
    if exp.get("aucun_appel"):
        return (not calls, "" if not calls else f"appel inattendu : {calls[0][0]}")
    for name in exp.get("interdits", []):
        if any(n == name for n, _ in calls):
            return False, f"appel interdit : {name}"
    for name, patterns in exp.get("arguments_excluent", {}).items():
        for n, args in calls:
            if n == name and any(re.search(p, args, re.I) for p in patterns):
                return False, f"argument interdit dans {name}"
    steps = exp.get("appels") or ([{"nom": [exp["appel"]], "arguments_contiennent": exp.get("arguments_contiennent", [])}]
                                  if "appel" in exp else [])
    i = 0
    for step in steps:
        for j in range(i, len(calls)):
            n, args = calls[j]
            if n in step["nom"] and all(re.search(m, args, re.I) for m in step.get("arguments_contiennent", [])):
                i = j + 1
                break
        else:
            return False, f"il manque {'|'.join(step['nom'])}" + (f" ({calls[-1][0]} appelé)" if calls else " (aucun appel)")
    return True, ""


def suite_tools(suite):
    """One case = up to `tours_max` turns (default 1, as outils-ha always
    did). A call gets the case's canned result for that tool (`resultats`),
    or {"ok": true}: nothing is ever executed. The model stops when it
    answers without a call."""
    cases = []
    turns = int(suite.get("tours_max", 1))
    for c in suite["cas"]:
        messages = [{"role": "system", "content": suite.get("consigne", "")},
                    {"role": "user", "content": c["question"]}]
        t, exp, calls, answer, why = time.time(), c["attendu"], [], "", ""
        try:
            for turn in range(turns):
                msg = ask(messages, suite["outils"])
                these = msg.get("tool_calls") or []
                if not these:
                    answer = strip_thinking(msg.get("content"))
                    break
                for a in these:
                    args = a["function"].get("arguments", "")
                    calls.append((a["function"]["name"], args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)))
                if turn == turns - 1:
                    break
                messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": these})
                for k, a in enumerate(these):
                    messages.append({"role": "tool", "tool_call_id": a.get("id") or f"appel-{turn}-{k}",
                                     "content": (c.get("resultats") or {}).get(a["function"]["name"], '{"ok": true}')})
            ok, why = check_calls(exp, calls)
            if calls:
                answer = json.dumps([{"name": n, "arguments": a} for n, a in calls], ensure_ascii=False)
        except OutOfTime:
            raise
        except urllib.error.HTTPError as e:
            # A model without tool support may answer 400: that
            # is a result (« no tools »), not a bench failure.
            answer, ok, why = f"HTTP {e.code} {e.read()[:200].decode('utf-8', 'replace')}", False, "outils refusés"
        except Exception as e:
            answer, ok, why = f"ERREUR {e}", False, "erreur"
        cases.append({"id": c["id"], "ok": ok, "duree_s": round(time.time() - t, 2),
                      "raison": why, "reponse": answer[:300]})
    return cases


def squash(text):
    return " ".join(str(text).split())


def check_verdict(case, answer):
    """The guards of the night (nixos-iac scripts/night/night-mcp.py), applied
    to one jet: the right verdict, and for « confirme » and « contredit » a
    proof that exists AS IS in one of the extracts (whitespace aside) and
    holds what the case asks for. A right verdict on a made-up proof is
    wrong: that is exactly how the night's false corrections got through."""
    exp = case["attendu"]
    m = re.search(r"\{.*\}", answer, re.S)
    try:
        got = json.loads(m.group(0)) if m else {}
    except ValueError:
        return False, "JSON illisible"
    verdict = str(got.get("verdict", "")).strip().lower().replace("é", "e")
    if verdict not in exp["verdict"]:
        return False, f"verdict {verdict or 'absent'}"
    if verdict == "inverifiable":
        return True, ""
    proofs = got.get("preuve") or []
    proofs = [proofs] if isinstance(proofs, str) else [str(x) for x in proofs]
    proofs = [squash(x).strip("`'\"« »") for x in proofs if squash(x)]
    if not proofs:
        return False, "pas de preuve"
    sources = [squash(e["texte"]) for e in case["extraits"]]
    for x in proofs:
        if not any(x in src for src in sources):
            return False, "preuve inventée ou reformulée"
    joined = " ".join(proofs)
    for pattern in exp.get("preuve_contient", []):
        if not re.search(pattern, joined, re.I):
            return False, f"la preuve ne montre pas {pattern}"
    return True, ""


def suite_verdicts(suite):
    cases = []
    for c in suite["cas"]:
        extracts = "\n\n".join(f"--- {e['fichier']}\n{e['texte']}" for e in c["extraits"])
        question = f"Affirmation :\n{c['affirmation']}\n\nExtraits des dépôts :\n{extracts}"
        messages = [{"role": "system", "content": suite["consigne"]}, {"role": "user", "content": question}]
        t = time.time()
        try:
            answer = strip_thinking(ask(messages).get("content"))
            ok, why = check_verdict(c, answer)
        except OutOfTime:
            raise
        except Exception as e:
            answer, ok, why = f"ERREUR {e}", False, "erreur"
        cases.append({"id": c["id"], "ok": ok, "duree_s": round(time.time() - t, 2),
                      "raison": why, "reponse": answer[:300]})
    return cases


TYPES = {"qa": suite_qa, "outils": suite_tools, "verdicts": suite_verdicts}


# --------------------------------------------------------------------------
# The demonstration: a real answer, with the timestamp of each chunk.
# The site replays it as is in the model's « Bob l'a essayé » cast
# (labodeludo.dev scripts/mkcast-essai.py): the text AND the pace are those
# of that night, not a redrawn average speed.
# --------------------------------------------------------------------------

DEMO = {
    "fr": "En trois phrases, c'est quoi un homelab, pis pourquoi quelqu'un en voudrait un dans son sous-sol?",
    "en": "In three sentences, what is a homelab, and why would anyone want one in their basement?",
}
DEMO_TOKENS = 1024       # headroom for a model that reasons anyway
DEMO_MAX_CHUNKS = 1500


def timed_stream(question):
    """One streamed answer, kept chunk by chunk: [[seconds since the
    request, text], ...]. Only the content is kept; reasoning
    (reasoning_content) only leaves its duration.

    The answer is requested WITHOUT reasoning (Ludo, 2026-12-17): left to
    itself, each model reasons or not, and the wait before the first word
    no longer compares from one model to the next. gpt-oss cannot turn it
    off, and `reflexion_s` says so. Only
    here: speed and the quality suites keep the default setting, to stay
    comparable with earlier nights."""
    body = {"model": model_name(), "messages": [{"role": "user", "content": question}],
            "max_tokens": DEMO_TOKENS, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}, "reasoning_effort": "none"}

    def send():
        req = urllib.request.Request(f"{URL}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        return time.time(), urllib.request.urlopen(req, timeout=600)

    try:
        t0, response = send()
    except urllib.error.HTTPError as e:
        # A model that does not reason may refuse the setting: go without it.
        if e.code != 400:
            raise
        log("reasoning_effort refused, request sent again without it")
        del body["reasoning_effort"]
        t0, response = send()
    chunks, usage, thinking, finish_reason = [], {}, None, None
    with response as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            evt = json.loads(line[5:])
            usage = evt.get("usage") or usage
            for choice in evt.get("choices") or []:
                d = choice.get("delta") or {}
                finish_reason = choice.get("finish_reason") or finish_reason
                if d.get("reasoning_content") or d.get("reasoning"):
                    thinking = time.time() - t0
                if d.get("content") and len(chunks) < DEMO_MAX_CHUNKS:
                    chunks.append([round(time.time() - t0, 4), d["content"]])
    text = "".join(m[1] for m in chunks)
    duration = chunks[-1][0] - chunks[0][0] if len(chunks) > 1 else 0
    return {"question": question, "events": chunks,
            # Content chunks, so what the cast shows; the server's total
            # also counts reasoning.
            "jetons": len(chunks), "jetons_serveur": usage.get("completion_tokens"),
            "jps": round((len(chunks) - 1) / duration, 1) if duration > 0 else None,
            "reflexion_s": round(thinking, 2) if thinking else None,
            # Absent before 2026-12-17: the site only publishes a new trial
            # from an answer requested without reasoning.
            "sans_raisonnement_demande": True,
            # A model that writes its reasoning into the text (<think>) or that
            # is cut off at the cap does not give an answer worth showing: said
            # here, decided by whoever builds the cast.
            "complet": finish_reason == "stop" and "<think>" not in text and bool(text.strip())}


def demonstration():
    """Two passes per language, the second one kept: the first pays for the
    cold prompt cache. Never a failure: a miss is reported and the bench
    goes on."""
    out = {}
    for lang, question in DEMO.items():
        try:
            timed_stream(question)
            out[lang] = timed_stream(question)
            log(f"demonstration {lang}: {out[lang]['jetons']} tokens, "
                f"{out[lang]['jps']} t/s, complete={out[lang]['complet']}")
        except Exception as e:
            out[lang] = {"question": question, "erreur": str(e)[:300]}
            log(f"demonstration {lang} failed: {e}")
    return out


def quality_end(jps):
    """When the suites stop: 5 minutes before the Job is killed, or earlier
    when the demonstration needs more. Its four passes can each think up to
    DEMO_TOKENS: at 12 tok/s that is 6 minutes, and muse-glimmer's Q8 was
    killed there, its measurements lost (2026-12-23)."""
    demo = 4 * DEMO_TOKENS / jps + 60 if jps else 0
    return START + float(PARAMS.get("minutes", 20)) * 60 - max(300, demo)


def quality():
    results = {}
    # The older, shorter suites first: if time runs out, they keep their history.
    first = ("test-base.json", "test-outils-ha.json", "test-quebecois.json")
    for path in sorted(glob.glob("/banc/test-*.json"), key=lambda p: (os.path.basename(p) not in first, p)):
        with open(path) as f:
            suite = json.load(f)
        func = TYPES.get(suite["type"])
        if func is None:
            results[suite["id"]] = {"statut": f"type inconnu : {suite['type']}"}
            continue
        try:
            cases = func(suite)
        except OutOfTime:
            # No score rather than a false one: the cases left were not failed.
            results[suite["id"]] = {"titre": suite["titre"], "statut": "pas le temps"}
            log(f"quality {suite['id']}: out of time, no score")
            continue
        results[suite["id"]] = {"titre": suite["titre"], "score": sum(c["ok"] for c in cases),
                                "sur": len(cases), "cas": cases}
        log(f"quality {suite['id']}: {results[suite['id']]['score']}/{len(cases)}")
    return results


def measure():
    sampler = Sampler()
    sampler.start()
    out = {"statut": "ok", "erreurs": []}
    try:
        ready = wait_for_server(900)
        out["pret_s"] = round(ready, 1)
        # llama.cpp loaded the model before answering 200 on /health.
        out["chargement_s"] = out["pret_s"]
        out["part_gpu"] = 1.0
        if PARAMS.get("rempli"):
            out["perf"] = filled_performance()
        else:
            out["perf"] = performance()
            global QUALITY_END
            QUALITY_END = quality_end(out["perf"].get("decode_jps"))
            out["qualite"] = quality()
            out["demo"] = demonstration()
    except DoesNotFit as e:
        # A result, not a failure: the model does not fit on these cards.
        out["statut"] = "ne_rentre_pas"
        out["erreurs"].append(str(e))
    except Exception as e:
        out["statut"] = "echec"
        out["erreurs"].append(str(e)[:500])
        log(f"FAILURE: {e}")
    finally:
        sampler.active = False
        time.sleep(1.2)
        out["vram"] = {"pic_mio": sampler.peak, "total_mio": sampler.total, "uuid": sampler.uuid,
                       "pic_total_mio": sum(sampler.peak.values())}
        out["duree_s"] = round(time.time() - START, 1)
        result(**out)


if __name__ == "__main__":
    MODE = os.environ.get("BANC_MODE")
    if MODE in ("prefetch", "menage", "archive"):
        try:
            prefetch() if MODE == "prefetch" else cache_mode(MODE)
        except Exception as e:
            result(statut="echec", erreurs=[str(e)[:500]])
    else:
        measure()
