"""Recording page for the wake words (eveil.tptpt.net), for authorised people
only.

What the page does, and why:
  - it guides the takes of a wake word ("Ok Bob", then others): the phrase,
    an instruction (distance, tone, TV), record, play back, keep or retry,
    and the progress towards the target count;
  - it also records the close negatives (phrases that sound like the word
    and must not trigger it) and the household ambience (table, TV), which
    serves every word;
  - after each take, the word's current model listens to it: the "Ok Bob"
    it misses, and the false detections in the ambience, show up right
    away. That is what was missing to understand why it hears one voice
    badly and not the other.

Access: Cloudflare Access sits in front of the address, and this server
verifies the signed token itself (Cf-Access-Jwt-Assertion: RS256 signature,
audience, issuer, expiry), like labo-mcp. Without a valid token, or for an
email missing from EVEIL_LOCUTEURS, everything is refused: a detour through
Traefik that skips Access yields nothing. No accounts here: the Access email
files the takes under a pseudonym (locuteur-1, locuteur-2), never a first
name, and each person only sees, plays and deletes their own takes.

Storage: the mots-eveil PVC (NAS, nfs-client), nothing elsewhere. The voices
stay there until Ludo deletes them (his decision of 2026-11-02, private use).
  mots/<mot>/fiche.json                      the phrase, its variants, its negatives
  prises/<mot>/<locuteur>/<type>/<id>.wav    positif | negatif, 16 kHz mono 16-bit
  prises/<mot>/<locuteur>/<type>/<id>.json   instruction, phrase, levels, verdict
  ambiance/<locuteur>/<jour>/<id>.wav|.json  table, TV: serves every word
  modeles/<mot>/actuel/<mot>.json + .tflite  the model that gives the verdict

A second page, /phrases, has nothing to do with the wake words: the same
people read (or say in their own words) the sentences of phrases.json, to
compare speech-to-text engines on their voices. A second set, voix.json, is for
the administrator alone: sentences read in character, kept at the microphone's
rate, to build a synthetic voice from his own. Their takes live apart, so the
wake-word trainer never picks them up:
  phrases/<jeu>/<locuteur>/<condition>/<id>.wav|.json   what was asked, what was said

Python with no dependency except pymicro-wakeword (the engine of the Voice PE
and of aria), installed at startup into /deps; if it is missing, the page
works and simply says it has no verdict.
"""

import base64
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import shutil
import struct
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

DEPS = os.environ.get("EVEIL_DEPS", "/deps")
if os.path.isdir(DEPS):
    sys.path.insert(0, DEPS)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("captation")

PORT = int(os.environ.get("PORT", "8080"))
DATA_DIR = Path(os.environ.get("EVEIL_DONNEES", "/donnees"))
STATIC_DIR = Path(os.environ.get("EVEIL_STATIQUE", "/app"))
TEAM = os.environ.get("EVEIL_ACCESS_EQUIPE", "").strip().rstrip("/")
AUD = os.environ.get("EVEIL_ACCESS_AUD", "").strip()
# {"email": "locuteur-1", ...}: in a Secret, never in git (the repo has a
# public snapshot, and these emails are the household's).
SPEAKERS = {k.strip().lower(): v for k, v in json.loads(os.environ.get("EVEIL_LOCUTEURS", "{}") or "{}").items()}
ADMIN = os.environ.get("EVEIL_ADMIN", "").strip().lower()  # creates the words
# Local testing only: without Access, a fixed email. Refused if the server
# listens anywhere other than 127.0.0.1, so it can never serve for real.
TEST_EMAIL = os.environ.get("EVEIL_ESSAI_COURRIEL", "").strip().lower()
LISTEN = os.environ.get("EVEIL_ECOUTE", "0.0.0.0")

RATE = 16000
LIMITS_S = {"positif": (0.5, 5.0), "negatif": (0.5, 7.0), "ambiance": (5.0, 35.0)}
PHRASE_LIMITS_S = (0.5, 20.0)
FREE = "libre"   # phrase id of a command said without a script
# A device's wake-ups (aria, 2026-11-04, agreed by Ludo): 2.5 s of sound
# BEFORE each wake-up, nothing after (the request to Bob is not kept),
# dropped off by the device itself on eveil-depot.tptpt.in with a token
# (Secret mots-eveil-depot), without Access. Not sorted within WAKES_DAYS
# days: deleted. Marked "false wake-up": becomes a negative of the word,
# kept like the other takes.
DROP_TOKEN = os.environ.get("EVEIL_DEPOT_JETON", "").strip()
DROP_HOST = os.environ.get("EVEIL_DEPOT_HOTE", "eveil-depot.tptpt.in").strip().lower()
WAKES_DAYS = float(os.environ.get("EVEIL_REVEILS_JOURS", "14"))
WAKE_LIMITS_S = (0.5, 4.0)
RE_DEVICE = re.compile(r"^(?!locuteur)[a-z0-9-]{2,30}$")
BODY_MAX = 2 * 1024 * 1024
RE_WORD = re.compile(r"^[a-z0-9_]{2,40}$")
RE_SPEAKER = re.compile(r"^[a-z0-9-]{2,30}$")

INSTRUCTIONS = [
    "De près, voix normale",
    "À 2 mètres, voix normale",
    "De l'autre bout de la pièce",
    "Dos tourné à l'appareil",
    "Chuchoté",
    "Fort, comme pour appeler",
    "Vite, en passant",
    "Lentement, fatigué",
    "Avec la télé ou de la musique",
    "Depuis la pièce d'à côté",
]

# 2026-11-12: "OK, ben" (as in "OK, ben fusionne la PR") woke Bob up in the
# dining room, with BOTH models, including the recent one at step 254.
# Hard negatives, to synthesise (fr-CA) and to have recorded.
NEGATIVES_OK_BEN = [
    "OK, ben", "ok ben", "OK ben là", "OK, ben oui", "OK, ben non",
    "OK, bin", "OK bon", "OK, ben fusionne la PR",
]
NEGATIVES_VERSION = 2  # ok_bob's sheet: the negatives above added once

OK_BOB = {
    "id": "ok_bob",
    "phrase": "Ok Bob",
    "variantes": ["Oké Bob", "O.K. Bob"],
    "negatifs_proches": [
        "OK bonne nuit", "au bout", "hockey, Bob ?", "Bobby", "OK, beau",
        "O.K. Rob", "OK, bon", "le bob", "OK boomer", "au bord",
    ] + NEGATIVES_OK_BEN,
    "positifs_vises": 50,
    "negatifs_par_phrase": 3,
    "cible_fausses_detections_h": 0.5,
}


# --- Cloudflare Access (taken from labo-mcp) -----------------------------------------

_certs = {"keys": {}, "at": 0.0}
_certs_lock = threading.Lock()
SHA256_INFO = bytes.fromhex("3031300d060960864801650304020105000420")


def b64dec(s):
    s = str(s)
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def access_keys(force=False):
    with _certs_lock:
        if force or not _certs["keys"] or time.monotonic() - _certs["at"] > 3600:
            with urllib.request.urlopen(TEAM + "/cdn-cgi/access/certs", timeout=10) as r:
                jwks = json.load(r)
            _certs["keys"] = {k["kid"]: (int.from_bytes(b64dec(k["n"]), "big"), int.from_bytes(b64dec(k["e"]), "big"))
                              for k in jwks.get("keys", ()) if k.get("kty") == "RSA"}
            _certs["at"] = time.monotonic()
        return _certs["keys"]


def rs256_ok(n, e, message, signature):
    k = (n.bit_length() + 7) // 8
    if len(signature) != k:
        return False
    em = pow(int.from_bytes(signature, "big"), e, n).to_bytes(k, "big")
    t = SHA256_INFO + hashlib.sha256(message).digest()
    expected = b"\x00\x01" + b"\xff" * (k - len(t) - 3) + b"\x00" + t
    return hmac.compare_digest(em, expected)


def access_email(headers):
    """The email of the Access token if it is valid, otherwise None."""
    if TEST_EMAIL:
        return TEST_EMAIL
    jwt = headers.get("Cf-Access-Jwt-Assertion", "")
    if not (jwt and TEAM and AUD):
        return None
    try:
        h64, p64, s64 = jwt.split(".")
        header, payload = json.loads(b64dec(h64)), json.loads(b64dec(p64))
        if header.get("alg") != "RS256":
            return None
        keys = access_keys()
        if header.get("kid") not in keys:
            keys = access_keys(force=True)
        n, e = keys[header["kid"]]
        if not rs256_ok(n, e, f"{h64}.{p64}".encode(), b64dec(s64)):
            return None
    except (ValueError, KeyError, TypeError, urllib.error.URLError, TimeoutError):
        return None
    aud = payload.get("aud")
    auds = aud if isinstance(aud, list) else [aud]
    if AUD not in auds or payload.get("iss") != TEAM or payload.get("exp", 0) < time.time():
        return None
    return str(payload.get("email", "")).lower() or None


# --- The words and their sheets ------------------------------------------------------


def slug(phrase):
    s = unicodedata.normalize("NFKD", phrase).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")[:40]


def read_json(p, default=None):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def migrate_negatives(path):
    """Once per sheet: adds the "OK, ben" negatives. A negative that Ludo
    removes afterwards does not come back (the `negatifs_v` marker rules)."""
    f = read_json(path)
    if not f or f.get("negatifs_v", 1) >= NEGATIVES_VERSION:
        return
    f["negatifs_proches"] = list(dict.fromkeys(f.get("negatifs_proches", []) + NEGATIVES_OK_BEN))
    f["negatifs_v"] = NEGATIVES_VERSION
    write_json(path, f)
    log.info("ok_bob sheet: \"OK, ben\" negatives added (%d close phrases)", len(f["negatifs_proches"]))


def words():
    root = DATA_DIR / "mots"
    if not (root / "ok_bob" / "fiche.json").exists():
        write_json(root / "ok_bob" / "fiche.json", dict(OK_BOB, cree=time.strftime("%Y-%m-%d")))
    migrate_negatives(root / "ok_bob" / "fiche.json")
    return sorted((f for f in (read_json(p) for p in root.glob("*/fiche.json")) if f), key=lambda f: f["id"])


def sheet(word):
    if not RE_WORD.match(word or ""):
        return None
    return read_json(DATA_DIR / "mots" / word / "fiche.json")


def suggest_negatives(phrase):
    """A starting point that Ludo corrects: each word alone, and common
    turns of phrase that start the same way."""
    phrase_words = [m for m in re.split(r"\s+", phrase.strip()) if m]
    s = list(dict.fromkeys(phrase_words))
    if phrase_words and phrase_words[0].lower().strip(".,") in ("ok", "o.k.", "oké", "okay"):
        s += ["OK bonne nuit", "OK, bon", "OK, c'est beau"]
    if len(phrase_words) > 1:
        s.append(" ".join(phrase_words[1:]) + " ?")
    return s


# --- The sound -----------------------------------------------------------------------


NATIVE_RATES = (44100, 48000)   # what a browser's microphone gives


def read_wav(body, rates=(RATE,)):
    """(int16 samples as bytes, duration s) if it is mono 16-bit PCM WAV at
    one of `rates` (16 kHz unless told otherwise); otherwise ValueError with
    the reason, which the page displays."""
    if len(body) < 44 or body[:4] != b"RIFF" or body[8:12] != b"WAVE":
        raise ValueError("pas un fichier WAV")
    pos, fmt, data = 12, None, None
    while pos + 8 <= len(body):
        name, size = body[pos:pos + 4], struct.unpack("<I", body[pos + 4:pos + 8])[0]
        chunk = body[pos + 8:pos + 8 + size]
        if name == b"fmt ":
            fmt = struct.unpack("<HHIIHH", chunk[:16])
        elif name == b"data":
            data = chunk
        pos += 8 + size + (size & 1)
    if not fmt or data is None:
        raise ValueError("WAV incomplet")
    encoding, channels, rate, _, _, bits = fmt
    if (encoding, channels, bits) != (1, 1, 16) or rate not in rates:
        wanted = " ou ".join(f"{r / 1000:g} kHz" for r in rates)
        raise ValueError(f"format {encoding}/{channels} canal/{rate} Hz/{bits} bits, attendu PCM mono {wanted} 16 bits")
    return data, len(data) / 2 / rate


def levels(pcm):
    import array
    a = array.array("h")
    a.frombytes(pcm[: len(pcm) // 2 * 2])
    if not a:
        return {"crete": 0.0, "rms": 0.0, "sature": 0.0}
    peak = max(abs(x) for x in a) / 32768
    rms = (sum(x * x for x in a) / len(a)) ** 0.5 / 32768
    clipped = sum(1 for x in a if abs(x) >= 32700) / len(a)
    return {"crete": round(peak, 4), "rms": round(rms, 5), "sature": round(clipped, 5)}


# --- The current model's verdict -----------------------------------------------------

_models = {}  # word -> (mtime, MicroWakeWord, config)
_models_lock = threading.Lock()
_engine = {"ok": None, "reason": ""}


def engine():
    if _engine["ok"] is None:
        try:
            global MicroWakeWord, MicroWakeWordFeatures
            from pymicro_wakeword import MicroWakeWord, MicroWakeWordFeatures  # noqa: F401
            _engine["ok"] = True
        except Exception as e:  # dependency missing at startup: no verdict
            _engine["ok"], _engine["reason"] = False, f"{type(e).__name__}: {e}"
            log.warning("no verdict: pymicro-wakeword missing (%s)", _engine["reason"])
    return _engine["ok"]


def model_path(word):
    return DATA_DIR / "modeles" / word / "actuel" / f"{word}.json"


def verdict(word, pcm):
    """{"prob", "seuil", "entendu"} from the word's current model, or None if
    there is none. The probability is the sliding average over
    sliding_window_size, as on the Voice PE; we keep its maximum."""
    p = model_path(word)
    if not p.exists() or not engine():
        return None
    with _models_lock:
        mt = p.stat().st_mtime
        if word not in _models or _models[word][0] != mt:
            config = read_json(p, {})
            _models[word] = (mt, MicroWakeWord.from_config(p), config)
        _, model, config = _models[word]
        micro = config.get("micro", {})
        window = int(micro.get("sliding_window_size", 5))
        cutoff = float(micro.get("probability_cutoff", 0.9))
        model.reset()
        features = MicroWakeWordFeatures()
        probs, peak = [], 0.0
        for f in features.process_streaming(pcm):
            pr = model.process_streaming_prob(f)
            if pr is None:
                continue
            # process_streaming_prob returns 0.0 between two steps (stride): we
            # only keep the real inferences, one every 30 ms.
            if pr == 0.0 and len(model._features) != 0:
                continue
            probs.append(pr)
            if len(probs) >= window:
                peak = max(peak, sum(probs[-window:]) / window)
    return {"prob": round(peak, 3), "seuil": cutoff, "entendu": peak >= cutoff}


def ambience_verdicts(pcm):
    """For the ambience: each word that has a model, and whether it triggered."""
    out = {}
    for f in words():
        v = verdict(f["id"], pcm)
        if v:
            out[f["id"]] = v
    return out


# --- The takes -----------------------------------------------------------------------


def new_id():
    return time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)


def takes_dir(word, speaker, type_):
    return DATA_DIR / "prises" / word / speaker / type_


def count(word, speaker):
    pos = len(list(takes_dir(word, speaker, "positif").glob("*.wav")))
    # Per instruction: the page offers the one done least. With the total
    # count modulo the list, a series of 5 jumped 5 at a time and only
    # showed two instructions alternating.
    per_instruction = {c: 0 for c in INSTRUCTIONS}
    for j in takes_dir(word, speaker, "positif").glob("*.json"):
        c = read_json(j, {}).get("consigne", "")
        if c in per_instruction:
            per_instruction[c] += 1
    neg = {}
    for j in takes_dir(word, speaker, "negatif").glob("*.json"):
        m = read_json(j, {})
        neg[m.get("phrase", "")] = neg.get(m.get("phrase", ""), 0) + 1
    amb = 0.0
    for j in (DATA_DIR / "ambiance" / speaker).glob("*/*.json"):
        amb += float(read_json(j, {}).get("duree", 0))
    return {"positif": pos, "par_consigne": per_instruction, "negatif": neg, "ambiance_s": round(amb)}


def list_takes(word, speaker):
    out = []
    for type_ in ("positif", "negatif"):
        for j in sorted(takes_dir(word, speaker, type_).glob("*.json"), reverse=True):
            m = read_json(j, {})
            m["chemin"] = str(j.with_suffix(".wav").relative_to(DATA_DIR))
            m["type"] = type_
            out.append(m)
    for j in sorted((DATA_DIR / "ambiance" / speaker).glob("*/*.json"), reverse=True)[:200]:
        m = read_json(j, {})
        m["chemin"] = str(j.with_suffix(".wav").relative_to(DATA_DIR))
        m["type"] = "ambiance"
        out.append(m)
    return out


def owned_take(path, speaker):
    """The targeted WAV file, if it really belongs to this speaker, otherwise None."""
    try:
        p = (DATA_DIR / path).resolve()
        p.relative_to(DATA_DIR.resolve())
    except (ValueError, OSError):
        return None
    parts = p.relative_to(DATA_DIR.resolve()).parts
    if p.suffix != ".wav":
        return None
    if len(parts) == 5 and parts[0] == "prises" and parts[2] == speaker:
        return p
    if len(parts) == 5 and parts[0] == "phrases" and parts[2] == speaker:
        return p
    if len(parts) == 4 and parts[0] == "ambiance" and parts[1] == speaker:
        return p
    return None


def wake_file(path):
    """The WAV of a wake-up to sort (reveils/<appareil>/<jour>/<id>.wav), otherwise None."""
    try:
        p = (DATA_DIR / path).resolve()
        parts = p.relative_to(DATA_DIR.resolve()).parts
    except (ValueError, OSError):
        return None
    if p.suffix == ".wav" and len(parts) == 4 and parts[0] == "reveils" and RE_DEVICE.match(parts[1]):
        return p
    return None


def purge_wakes():
    """Deletes the wake-ups not sorted within WAKES_DAYS days."""
    cutoff = time.time() - WAKES_DAYS * 86400
    n = 0
    for w in (DATA_DIR / "reveils").glob("*/*/*.wav"):
        try:
            if w.stat().st_mtime < cutoff:
                w.unlink()
                w.with_suffix(".json").unlink(missing_ok=True)
                n += 1
        except OSError:
            pass
    for d in sorted((DATA_DIR / "reveils").glob("*/*"), reverse=True):
        try:
            d.rmdir()  # only if it is empty
        except OSError:
            pass
    if n:
        log.info("wake-ups: %d clip(s) older than %g days deleted", n, WAKES_DAYS)
    return n


def list_wakes():
    out = []
    for j in sorted((DATA_DIR / "reveils").glob("*/*/*.json"), key=lambda x: x.name, reverse=True)[:300]:
        m = read_json(j, {})
        if j.with_suffix(".wav").exists():
            m["chemin"] = str(j.with_suffix(".wav").relative_to(DATA_DIR))
            out.append(m)
    return out


# --- The sentences for speech-to-text ------------------------------------------------


SET_FILES = ("phrases.json", "voix.json")


def sentence_sets(me):
    """The sets this person may record, by id. A set marked « admin » builds a
    synthetic voice: only the administrator's own voice goes there."""
    sets = (read_json(STATIC_DIR / f, {}) for f in SET_FILES)
    return {d["jeu"]: d for d in sets if d.get("jeu") and (me["admin"] or not d.get("admin"))}


def sentence_set(me, name):
    sets = sentence_sets(me)
    d = sets.get(name or next(iter(sets), ""))
    if not d:
        raise ValueError("jeu inconnu")
    return d


def set_rates(d):
    return NATIVE_RATES if d.get("frequence") == "native" else (RATE,)


def phrases_dir(speaker, name):
    return DATA_DIR / "phrases" / name / speaker


def list_phrases(speaker, name):
    out = []
    for j in sorted(phrases_dir(speaker, name).glob("*/*.json"), key=lambda x: x.name, reverse=True):
        m = read_json(j, {})
        if j.with_suffix(".wav").exists():
            m["chemin"] = str(j.with_suffix(".wav").relative_to(DATA_DIR))
            out.append(m)
    return out


def said(text):
    """What the person really said: the reference the engines are scored on."""
    text = " ".join(str(text or "").split())[:300]
    if not text:
        raise ValueError("écrivez ce qui a été dit")
    return text


# --- HTTP ----------------------------------------------------------------------------

CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                 ".css": "text/css; charset=utf-8"}
STATIC_FILES = {"/": "page.html", "/app.js": "app.js", "/capteur.js": "capteur.js", "/commun.js": "commun.js",
                "/phrases": "phrases.html", "/phrases.js": "phrases.js"}
CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
       "media-src 'self' blob:; img-src 'self' data:; connect-src 'self'; "
       "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")


class Handler(BaseHTTPRequestHandler):
    server_version = "captation"
    sys_version = ""

    def log_message(self, fmt, *args):  # the log names the speaker, never the email
        pass

    def send(self, code, body, type_="application/json; charset=utf-8", headers=()):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", type_)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("Permissions-Policy", "microphone=(self), camera=(), geolocation=()")
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def error(self, code, message):
        self.send(code, {"erreur": message})

    def who(self):
        email = access_email(self.headers)
        if not email:
            self.error(403, "accès refusé : passez par eveil.tptpt.net (Cloudflare Access)")
            return None
        speaker = SPEAKERS.get(email)
        if not speaker or not RE_SPEAKER.match(speaker):
            self.error(403, "ce compte n'a pas accès à la captation")
            return None
        return {"locuteur": speaker, "admin": bool(ADMIN) and email == ADMIN}

    def body(self, maximum=BODY_MAX):
        """The request body, kept as is (the WAV is written byte for byte)."""
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > maximum:
            raise ValueError(f"taille {n} hors limites")
        self.raw_wav = self.rfile.read(n)
        return self.raw_wav

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/healthz":
            return self.send(200, {"ok": True, "verdict": bool(engine())})
        if self.via_drop_host():
            return self.error(404, "inconnu")
        me = self.who()
        if not me:
            return
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path in STATIC_FILES:
            p = STATIC_DIR / STATIC_FILES[url.path]
            return self.send(200, p.read_bytes(), CONTENT_TYPES[p.suffix])
        if url.path == "/api/etat":
            word_list = words()
            word = q.get("mot") or (word_list[0]["id"] if word_list else "")
            f = sheet(word)
            if not f:
                return self.error(404, "mot inconnu")
            return self.send(200, {
                "moi": me,
                "mots": [{"id": m["id"], "phrase": m["phrase"]} for m in word_list],
                "fiche": f,
                "consignes": INSTRUCTIONS,
                "compte": count(word, me["locuteur"]),
                "prises": list_takes(word, me["locuteur"]),
                "modele": model_path(word).exists(),
                "verdict": bool(engine()),
                "demande": read_json(DATA_DIR / "mots" / word / "demande.json"),
                "dernier": read_json(DATA_DIR / "mots" / word / "dernier.json"),
            })
        if url.path == "/api/phrases":
            try:
                d = sentence_set(me, q.get("jeu"))
            except ValueError as e:
                return self.error(404, str(e))
            return self.send(200, {
                "moi": me, "jeux": [{"id": k, "titre": v.get("titre", k)} for k, v in sentence_sets(me).items()],
                "jeu": d["jeu"], "titre": d.get("titre", d["jeu"]), "question": d.get("question", ""),
                "consigne": d.get("consigne", ""), "note": d.get("note", ""),
                "natif": d.get("frequence") == "native",
                "conditions": d["conditions"], "phrases": d["phrases"],
                "prises": list_phrases(me["locuteur"], d["jeu"])})
        if url.path == "/api/suggestions":
            return self.send(200, {"negatifs_proches": suggest_negatives(q.get("phrase", ""))})
        if url.path == "/api/reveils":
            if not me["admin"]:
                return self.error(403, "les réveils sont réservés à l'administrateur")
            purge_wakes()
            return self.send(200, {"reveils": list_wakes(), "jours": WAKES_DAYS})
        if url.path == "/api/son":
            p = owned_take(q.get("chemin", ""), me["locuteur"]) or (me["admin"] and wake_file(q.get("chemin", "")))
            if not p or not p.exists():
                return self.error(404, "prise introuvable")
            return self.send(200, p.read_bytes(), "audio/wav")
        self.error(404, "inconnu")

    def via_drop_host(self):
        return (self.headers.get("Host") or "").split(":")[0].strip().lower() == DROP_HOST

    def do_POST(self):
        url = urlparse(self.path)
        if url.path == "/depot/reveil":
            try:
                return self.drop_wake({k: v[0] for k, v in parse_qs(url.query).items()})
            except ValueError as e:
                return self.error(400, str(e))
        if self.via_drop_host():
            return self.error(404, "inconnu")
        me = self.who()
        if not me:
            return
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        # No CSRF possible from another site (Access requires its cookie, and
        # a foreign origin is refused), but we state it explicitly.
        origin = self.headers.get("Origin")
        if origin and urlparse(origin).netloc != self.headers.get("Host"):
            return self.error(403, "origine refusée")
        try:
            if url.path == "/api/prises":
                return self.receive(me, q)
            if url.path == "/api/phrases":
                return self.receive_phrase(me, q)
            if url.path == "/api/phrases/corriger":
                return self.correct_phrase(me)
            if url.path == "/api/phrases/effacer":
                return self.delete_phrases(me)
            if url.path == "/api/mots":
                return self.create_word(me)
            if url.path == "/api/effacer":
                return self.delete(me)
            if url.path == "/api/entrainer":
                return self.request_training(me)
            if url.path == "/api/reveils/trier":
                return self.sort_wake(me)
        except ValueError as e:
            return self.error(400, str(e))
        self.error(404, "inconnu")

    def receive(self, me, q):
        type_ = q.get("type", "")
        if type_ not in LIMITS_S:
            raise ValueError("type inconnu")
        pcm, duration = read_wav(self.body())
        low, high = LIMITS_S[type_]
        if not low <= duration <= high:
            raise ValueError(f"durée {duration:.1f} s hors de {low}–{high} s")
        n = levels(pcm)
        ident = new_id()
        meta = {"id": ident, "duree": round(duration, 2), "niveaux": n,
                "appareil": (self.headers.get("User-Agent") or "")[:200],
                "quand": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        if type_ == "ambiance":
            folder = DATA_DIR / "ambiance" / me["locuteur"] / time.strftime("%Y%m%d")
            meta["verdicts"] = ambience_verdicts(pcm)
            meta["lieu"] = (q.get("lieu") or "")[:60]
        else:
            word = q.get("mot", "")
            f = sheet(word)
            if not f:
                raise ValueError("mot inconnu")
            meta["mot"] = word
            if type_ == "positif":
                meta["phrase"] = f["phrase"]
                meta["consigne"] = (q.get("consigne") or "")[:80]
            else:
                phrase = q.get("phrase", "")
                if phrase not in f.get("negatifs_proches", []):
                    raise ValueError("phrase négative inconnue pour ce mot")
                meta["phrase"] = phrase
            meta["verdict"] = verdict(word, pcm)
            folder = takes_dir(word, me["locuteur"], type_)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{ident}.wav").write_bytes(self.raw_wav)
        write_json(folder / f"{ident}.json", meta)
        log.info("take %s %s %s %.1f s", me["locuteur"], type_, meta.get("mot", "-"), duration)
        meta["chemin"] = str((folder / f"{ident}.wav").relative_to(DATA_DIR))
        meta["type"] = type_
        self.send(201, meta)

    def receive_phrase(self, me, q):
        d = sentence_set(me, q.get("jeu"))
        texts = {p["id"]: p["texte"] for p in d["phrases"]} | {FREE: ""}
        condition, phrase = q.get("condition", ""), q.get("phrase", "")
        if condition not in {c["id"] for c in d["conditions"]}:
            raise ValueError("condition inconnue")
        if phrase not in texts:
            raise ValueError("phrase inconnue")
        text = said(q.get("dit") or texts[phrase])
        pcm, duration = read_wav(self.body(), set_rates(d))
        low, high = PHRASE_LIMITS_S
        if not low <= duration <= high:
            raise ValueError(f"durée {duration:.1f} s hors de {low}–{high} s")
        ident = new_id()
        meta = {"id": ident, "jeu": d["jeu"], "phrase": phrase, "texte": texts[phrase], "dit": text,
                "condition": condition, "duree": round(duration, 2),
                "frequence": round(len(pcm) / 2 / duration), "niveaux": levels(pcm),
                "appareil": (self.headers.get("User-Agent") or "")[:200],
                "quand": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        folder = phrases_dir(me["locuteur"], d["jeu"]) / condition
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{ident}.wav").write_bytes(self.raw_wav)
        write_json(folder / f"{ident}.json", meta)
        # The set as it was when recorded, next to its takes: the speech-to-text
        # bench reads the keys of each sentence there (banc-modeles/stt.py).
        write_json(DATA_DIR / "phrases" / d["jeu"] / "jeu.json", d)
        log.info("sentence %s %s %s %.1f s", me["locuteur"], phrase, condition, duration)
        self.send(201, dict(meta, chemin=str((folder / f"{ident}.wav").relative_to(DATA_DIR))))

    def correct_phrase(self, me):
        d = json.loads(self.body(4096) or b"{}")
        p = owned_take(str(d.get("chemin", "")), me["locuteur"])
        if not p or not p.exists() or p.relative_to(DATA_DIR.resolve()).parts[0] != "phrases":
            return self.error(404, "prise introuvable")
        meta = dict(read_json(p.with_suffix(".json"), {}), dit=said(d.get("dit")))
        write_json(p.with_suffix(".json"), meta)
        self.send(200, meta)

    def delete_phrases(self, me):
        d = json.loads(self.body(4096) or b"{}")
        if d.get("confirmation") != "EFFACER":
            raise ValueError("confirmation manquante")
        root = phrases_dir(me["locuteur"], sentence_set(me, str(d.get("jeu", "")))["jeu"])
        n = sum(1 for _ in root.rglob("*.wav")) if root.exists() else 0
        if root.exists():
            shutil.rmtree(root)
        log.info("set %s deleted for %s: %d takes", root.parent.name, me["locuteur"], n)
        self.send(200, {"efface": n})

    def drop_wake(self, q):
        """A device (aria) drops off the seconds before a wake-up. The only
        path without Access: the token from the mots-eveil-depot Secret rules."""
        given = (self.headers.get("Authorization") or "").removeprefix("Bearer ").strip()
        if not DROP_TOKEN or not hmac.compare_digest(given.encode(), DROP_TOKEN.encode()):
            return self.error(403, "jeton refusé")
        device, word = q.get("appareil", ""), q.get("mot", "")
        if not RE_DEVICE.match(device):
            raise ValueError("appareil invalide")
        if not sheet(word):
            raise ValueError("mot inconnu")
        pcm, duration = read_wav(self.body(256 * 1024))
        if not WAKE_LIMITS_S[0] <= duration <= WAKE_LIMITS_S[1]:
            raise ValueError(f"durée {duration:.1f} s hors de {WAKE_LIMITS_S[0]}–{WAKE_LIMITS_S[1]} s")

        def number(key):
            try:
                return round(float(q.get(key, "")), 3)
            except ValueError:
                return None

        ident = new_id()
        meta = {"id": ident, "appareil": device, "mot": word, "duree": round(duration, 2), "niveaux": levels(pcm),
                "score": number("score"), "seuil": number("seuil"), "tele": q.get("tele", "")[:20],
                "modele": q.get("modele", "")[:80], "quand": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "verdict": verdict(word, pcm)}
        folder = DATA_DIR / "reveils" / device / time.strftime("%Y%m%d")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{ident}.wav").write_bytes(self.raw_wav)
        write_json(folder / f"{ident}.json", meta)
        log.info("wake-up dropped off by %s (%s, score %s)", device, word, meta["score"])
        purge_wakes()
        self.send(201, {"id": ident})

    def sort_wake(self, me):
        """`faux`: the wake-up becomes a negative of the word (prises/<mot>/<appareil>/negatif);
        `effacer`: it is deleted."""
        if not me["admin"]:
            return self.error(403, "les réveils sont réservés à l'administrateur")
        d = json.loads(self.body(4096) or b"{}")
        p = wake_file(str(d.get("chemin", "")))
        if not p or not p.exists():
            return self.error(404, "réveil introuvable")
        as_ = d.get("comme")
        if as_ == "effacer":
            p.unlink()
            p.with_suffix(".json").unlink(missing_ok=True)
            log.info("wake-up deleted")
            return self.send(200, {"efface": 1})
        if as_ != "faux":
            raise ValueError("comme : faux ou effacer")
        meta = read_json(p.with_suffix(".json"), {})
        word, device = meta.get("mot", ""), p.parts[-3]
        if not sheet(word):
            raise ValueError("mot inconnu")
        meta.update({"phrase": "faux réveil", "origine": "reveil", "trie": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
        folder = takes_dir(word, device, "negatif")
        folder.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(folder / p.name))
        write_json(folder / p.with_suffix(".json").name, meta)
        p.with_suffix(".json").unlink(missing_ok=True)
        log.info("wake-up from %s marked false: negative of %s", device, word)
        self.send(200, {"negatif": str((folder / p.name).relative_to(DATA_DIR))})

    def create_word(self, me):
        if not me["admin"]:
            return self.error(403, "seul l'administrateur crée un mot")
        d = json.loads(self.body(64 * 1024) or b"{}")
        phrase = str(d.get("phrase", "")).strip()[:60]
        word = slug(phrase)
        if not RE_WORD.match(word):
            raise ValueError("phrase trop courte")
        if sheet(word):
            raise ValueError(f"le mot {word} existe déjà")
        negs = [str(x).strip()[:60] for x in d.get("negatifs_proches", []) if str(x).strip()][:30]
        variants = [str(x).strip()[:60] for x in d.get("variantes", []) if str(x).strip()][:10]
        f = dict(OK_BOB, id=word, phrase=phrase, variantes=variants, negatifs_proches=negs,
                 cree=time.strftime("%Y-%m-%d"))
        write_json(DATA_DIR / "mots" / word / "fiche.json", f)
        log.info("word created: %s", word)
        self.send(201, f)

    def request_training(self, me):
        """Writes mots/<mot>/demande.json: the trainer's next run
        (Cronicle « Entraîner les mots d'éveil ») picks it up."""
        if not me["admin"]:
            return self.error(403, "seul l'administrateur lance un entraînement")
        d = json.loads(self.body(4096) or b"{}")
        word = str(d.get("mot", ""))
        if not sheet(word):
            raise ValueError("mot inconnu")
        request = {"par": me["locuteur"], "quand": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        write_json(DATA_DIR / "mots" / word / "demande.json", request)
        log.info("training requested: %s", word)
        self.send(201, request)

    def delete(self, me):
        d = json.loads(self.body(4096) or b"{}")
        if d.get("tout"):
            if d.get("confirmation") != "EFFACER":
                raise ValueError("confirmation manquante")
            n = 0
            for root in [*(DATA_DIR / "prises").glob(f"*/{me['locuteur']}"), DATA_DIR / "ambiance" / me["locuteur"]]:
                if root.exists():
                    n += sum(1 for _ in root.rglob("*.wav"))
                    shutil.rmtree(root)
            log.info("everything deleted for %s: %d takes", me["locuteur"], n)
            return self.send(200, {"efface": n})
        p = owned_take(str(d.get("chemin", "")), me["locuteur"])
        if not p or not p.exists():
            return self.error(404, "prise introuvable")
        p.unlink()
        p.with_suffix(".json").unlink(missing_ok=True)
        log.info("take deleted by %s", me["locuteur"])
        self.send(200, {"efface": 1})


def main():
    if TEST_EMAIL and LISTEN != "127.0.0.1":
        sys.exit("EVEIL_ESSAI_COURRIEL is only allowed with EVEIL_ECOUTE=127.0.0.1")
    if not TEST_EMAIL and not (TEAM and AUD and SPEAKERS):
        log.warning("Access or EVEIL_LOCUTEURS missing: everything will be refused (403)")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    words()
    engine()
    log.info("captation on %s:%d, %d speaker(s), verdict %s, wake-up drop-off %s", LISTEN, PORT, len(SPEAKERS),
             "yes" if _engine["ok"] else "no", "open" if DROP_TOKEN else "closed (no token)")

    def purge_loop():
        while True:
            try:
                purge_wakes()
            except Exception as e:  # a failed purge does not kill the page
                log.warning("wake-up purge: %s", e)
            time.sleep(3600)

    threading.Thread(target=purge_loop, daemon=True).start()
    ThreadingHTTPServer((LISTEN, PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
