#!/usr/bin/env python3
"""The speech-to-text bench: one model, one card, one set of clips.

Runs in a disposable Job (voix-job.json) on a node with a GPU. The question:
which open engine hears Québec French best, and what does it cost on a
gamer's card? For each clip, one request at a time, the way a voice assistant
asks: word error rate against the reference, time taken, video memory.

  VOIX_MODELE  an id of stt-catalogue.json, or a whole entry in JSON (a model
               the night watch found: veille_voix.py)
  VOIX_JEU     a set of clips: an id of « jeux » (built once into /cache), or
               a folder of <id>.wav + <id>.json ({"dit": ...}) under /jeux, or
               a model of the synthesis bench (its sentences, read back)
  VOIX_CLIPS   optional: only the first N clips (a trial)
  VOIX_MODE    « menage »: only the cleanup of the node's cache, no measurement

The model and the clips are taken from the NAS when it has them, copied there
after a good run, and the node's cache is cleaned at every start
(voix_cache.py, « cache » in stt-catalogue.json).

The result comes out on ONE line « STT-RESULTAT {json} »; every transcript is
kept next to it in /cache/resultats. Strings in the result stay in French,
like the model bench: they are read by the owner.

The scoring (normalise, wer, keys) needs nothing but the standard library and
is tested offline (test_stt.py); the heavy imports are inside the functions.
"""
import glob
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
import unicodedata
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import voix_cache  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get("STT_CACHE", "/cache")
START = time.time()
RATE = 16000


def log(msg):
    print(f"[stt {time.time() - START:7.1f}s] {msg}", flush=True)


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

UNITS = ["zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix", "onze", "douze",
         "treize", "quatorze", "quinze", "seize"]
TENS = {20: "vingt", 30: "trente", 40: "quarante", 50: "cinquante", 60: "soixante"}


def number(n):
    """An integer in French words, the way it is said: 71 « soixante et onze »,
    80 « quatre-vingts », 1995 « mille neuf cent quatre-vingt-quinze »."""
    if n < 17:
        return UNITS[n]
    if n < 20:
        return "dix-" + UNITS[n - 10]
    if n < 70:
        t, u = n // 10 * 10, n % 10
        return TENS[t] + ("" if not u else " et un" if u == 1 else "-" + UNITS[u])
    if n < 80:
        return "soixante" + (" et onze" if n == 71 else "-" + number(n - 60))
    if n < 100:
        return "quatre-vingt" + ("s" if n == 80 else "-" + number(n - 80))
    if n < 1000:
        h, r = divmod(n, 100)
        return ("cent" if h == 1 else UNITS[h] + " cent") + ("s" if h > 1 and not r else "") + (" " + number(r) if r else "")
    if n < 1000000:
        k, r = divmod(n, 1000)
        return ("mille" if k == 1 else re.sub(r"(vingt|cent)s$", r"\1", number(k)) + " mille") + (" " + number(r) if r else "")
    m, r = divmod(n, 1000000)
    return number(m) + " million" + ("s" if m > 1 else "") + (" " + number(r) if r else "")


def normalise(text):
    """What is compared: lower case, numbers in words on both sides (an engine
    that writes « 19,5 » and one that writes « dix-neuf et demi » are not told
    apart by spelling alone, but « 12 » and « douze » are the same answer), no
    punctuation, elisions and hyphens opened."""
    t = unicodedata.normalize("NFKC", str(text)).lower().replace("œ", "oe").replace("æ", "ae")
    t = re.sub(r"[’`´]", "'", t)
    t = re.sub(r"(\d+)\s*h\s*(\d{2})\b", lambda m: f"{m[1]} heures {m[2]}", t)
    t = re.sub(r"(\d+)\s*h\b", lambda m: f"{m[1]} heures", t)
    t = re.sub(r"(\d+),(\d{2})\s*\$", r"\1 dollars \2", t)          # said « 97 dollars 35 »
    t = t.replace("%", " pour cent ").replace("$", " dollars ").replace("°c", " degrés ").replace("°", " degrés ")
    t = re.sub(r"\b1er\b", "premier", t).replace("1re", "première")
    # 1 995 -> 1995, but a phone number said in groups stays in groups.
    t = re.sub(r"(?<!\d)(?<!\d[ \u00a0\u202f])(\d{1,3})[ \u00a0\u202f](\d{3})(?!\d|[- \u00a0\u202f]\d)", r"\1\2", t)
    t = re.sub(r"(\d+),(\d+)", lambda m: f"{m[1]} virgule {m[2]}", t)
    # A leading zero is said (« zéro un quatre deux »): digit by digit.
    t = re.sub(r"\d+", lambda m: " ".join(UNITS[int(c)] for c in m[0]) if m[0].startswith("0") and len(m[0]) > 1
               else number(int(m[0])) if len(m[0]) < 10 else m[0], t)
    t = re.sub(r"[^\w\s]", " ", t).replace("_", " ")
    # « quatre-vingts », « deux cents », « une heure »: the plural is a spelling
    # rule, not a word.
    return [{"vingts": "vingt", "cents": "cent", "heure": "heures"}.get(w, w) for w in t.split()]


def edits(ref, hyp):
    """Levenshtein distance between two sequences."""
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def keys_found(keys, hyp_words):
    """How many of a sentence's keys the transcript holds. A key lists its
    accepted forms, separated by « | »: « 12|douze », « pis|puis »."""
    hyp = " " + " ".join(hyp_words) + " "
    return sum(any(" " + " ".join(normalise(form)) + " " in hyp for form in key.split("|")) for key in keys)


def score(rows):
    """rows: [{"ref", "hyp", "cles"?}]. Aggregated like everyone does: the sum
    of the errors over the sum of the reference words, not a mean of rates."""
    words = chars = word_errors = char_errors = keys = keys_ok = exact = 0
    for r in rows:
        ref, hyp = normalise(r["ref"]), normalise(r["hyp"])
        words += len(ref)
        word_errors += edits(ref, hyp)
        chars += len(" ".join(ref))
        char_errors += edits(" ".join(ref), " ".join(hyp))
        exact += ref == hyp
        keys += len(r.get("cles") or [])
        keys_ok += keys_found(r.get("cles") or [], hyp)
    out = {"clips": len(rows), "mots": words, "wer": round(word_errors / max(words, 1), 4),
           "cer": round(char_errors / max(chars, 1), 4), "exactes": exact}
    if keys:
        out.update(cles=keys, cles_ok=keys_ok)
    return out


# --------------------------------------------------------------------------
# The clips
# --------------------------------------------------------------------------

def read_wav(path):
    import soundfile
    sound, rate = soundfile.read(path, dtype="float32", always_2d=True)
    sound = sound.mean(axis=1)
    if rate != RATE:
        from scipy.signal import resample_poly
        sound = resample_poly(sound, RATE, rate).astype("float32")
    return sound


def build_set(name, conf):
    """Builds a catalogue set once into /cache/jeux/<name>: 16 kHz WAV files
    and jeu.json. The choice is a pure function of the dataset, so two nodes
    build the same set."""
    import io
    import pyarrow.parquet as pq
    import soundfile
    from scipy.signal import resample_poly
    dest = f"{CACHE}/jeux/{name}"
    os.makedirs(dest + ".part", exist_ok=True)
    tree = json.load(urllib.request.urlopen(
        f"https://huggingface.co/api/datasets/{conf['depot']}/tree/{conf['revision']}/data", timeout=60))
    rows = []
    for f in sorted(x["path"] for x in tree if x["path"].endswith(".parquet")):
        local = f"{dest}.part/{os.path.basename(f)}"
        if not os.path.exists(local):
            log(f"downloading {f}")
            urllib.request.urlretrieve(f"https://huggingface.co/datasets/{conf['depot']}/resolve/{conf['revision']}/{f}",
                                       local + ".tmp")
            os.replace(local + ".tmp", local)
        table = pq.read_table(local, columns=["transcription", "speaker_id", "sentence_id", "up_votes", "down_votes", "split"])
        for i, r in enumerate(table.to_pylist()):
            if r["split"] in conf["splits"] and r["up_votes"] >= 2 and not r["down_votes"]:
                rows.append((hashlib.sha256(r["sentence_id"].encode()).hexdigest(), local, i, r))
    rows.sort(key=lambda x: x[0])
    per_speaker, clips = {}, []
    for digest, local, i, r in rows:
        if len(clips) >= conf["clips"]:
            break
        if per_speaker.get(r["speaker_id"], 0) >= conf["par_locuteur"]:
            continue
        audio = pq.read_table(local, columns=["audio"]).slice(i, 1).to_pylist()[0]["audio"]
        sound, rate = soundfile.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=True)
        sound = sound.mean(axis=1)
        if not 2 <= len(sound) / rate <= 15:
            continue
        if rate != RATE:
            sound = resample_poly(sound, RATE, rate).astype("float32")
        ident = digest[:16]
        soundfile.write(f"{dest}.part/{ident}.wav", sound, RATE, subtype="PCM_16")
        per_speaker[r["speaker_id"]] = per_speaker.get(r["speaker_id"], 0) + 1
        clips.append({"id": ident, "dit": r["transcription"], "duree": round(len(sound) / RATE, 2),
                      "locuteur": hashlib.sha256(r["speaker_id"].encode()).hexdigest()[:8]})
    for f in glob.glob(f"{dest}.part/*.parquet"):
        os.remove(f)
    with open(f"{dest}.part/jeu.json", "w") as f:
        json.dump({"jeu": name, "source": conf["depot"], "clips": clips}, f, ensure_ascii=False)
    os.replace(dest + ".part", dest)
    log(f"set {name}: {len(clips)} clips, {len(per_speaker)} speakers, {sum(c['duree'] for c in clips) / 60:.1f} min")


def load_set(name, catalogue):
    """[{"id", "dit", "cles", "chemin"}] of a catalogue set, or of a folder of
    takes (<id>.wav + <id>.json) such as the household's own recordings."""
    # A mounted folder of takes, or what the synthesis bench (tts.py) said.
    folder = next((f for f in (f"/jeux/{name}", f"{CACHE}/syntheses/{name}") if os.path.isdir(f)), "")
    if folder:
        clips, keys = [], {}
        if os.path.exists(f"{folder}/jeu.json"):       # written by the recording page
            with open(f"{folder}/jeu.json") as f:
                keys = {p["id"]: p.get("cles") or [] for p in json.load(f).get("phrases", [])}
        for j in sorted(glob.glob(f"{folder}/**/*.json", recursive=True)):
            wav = j[:-5] + ".wav"
            with open(j) as f:
                meta = json.load(f)
            if os.path.exists(wav) and meta.get("dit"):
                clips.append({"id": meta.get("id", os.path.basename(wav)), "dit": meta["dit"], "chemin": wav,
                              "cles": keys.get(meta.get("phrase"), []), "condition": meta.get("condition", "")})
        return clips
    if not os.path.exists(f"{CACHE}/jeux/{name}/jeu.json"):
        build_set(name, catalogue["jeux"][name])
    with open(f"{CACHE}/jeux/{name}/jeu.json") as f:
        return [dict(c, chemin=f"{CACHE}/jeux/{name}/{c['id']}.wav", cles=[]) for c in json.load(f)["clips"]]


# --------------------------------------------------------------------------
# The engines: each returns a function sound (16 kHz float32) -> text
# --------------------------------------------------------------------------

def engine_whisper(model, torch):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    kw = {"revision": model["revision"]}
    processor = WhisperProcessor.from_pretrained(model["depot"], **kw)
    net = WhisperForConditionalGeneration.from_pretrained(model["depot"], dtype=torch.float16, **kw).to("cuda").eval()

    def transcribe(sound):
        features = processor(sound, sampling_rate=RATE, return_tensors="pt").input_features.to("cuda", torch.float16)
        out = net.generate(features, language="fr", task="transcribe")
        return processor.batch_decode(out, skip_special_tokens=True)[0]
    return transcribe


def engine_cohere(model, torch):
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    kw = {"revision": model["revision"]}
    processor = AutoProcessor.from_pretrained(model["depot"], **kw)
    net = AutoModelForSpeechSeq2Seq.from_pretrained(model["depot"], dtype=torch.float16, **kw).to("cuda").eval()

    def transcribe(sound):
        inputs = processor.apply_transcription_request(sound, language="fr").to(net.device, dtype=net.dtype)
        out = net.generate(**inputs)
        return processor.decode(out, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0]
    return transcribe


def engine_pipeline(model, torch):
    from transformers import pipeline
    pipe = pipeline("automatic-speech-recognition", model=model["depot"], revision=model["revision"],
                    dtype=torch.float16, device=0)
    return lambda sound: pipe({"raw": sound, "sampling_rate": RATE})["text"]


ENGINES = {"whisper": engine_whisper, "cohere": engine_cohere, "pipeline": engine_pipeline}


def card():
    """(name, used MiB, total MiB) of the first visible card."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
    name, used, total = (x.strip() for x in out.split(","))
    return name, int(used), int(total)


def result(**fields):
    print("STT-RESULTAT " + json.dumps(fields, ensure_ascii=False), flush=True)


def main():
    with open(os.path.join(HERE, "stt-catalogue.json")) as f:
        catalogue = json.load(f)
    rules = catalogue["cache"]
    if os.environ.get("VOIX_MODE") == "menage":
        return result(statut="ok", menage=voix_cache.cleanup(rules["jours_si_archive"], rules["jours_sinon"]),
                      nas=voix_cache.nas())
    wanted = os.environ["VOIX_MODELE"]
    model = json.loads(wanted) if wanted.startswith("{") else next(m for m in catalogue["modeles"] if m["id"] == wanted)
    set_name = os.environ["VOIX_JEU"]
    base = {"modele": model["id"], "depot": model["depot"], "revision": model["revision"][:12], "jeu": set_name, "date": time.strftime("%Y-%m-%d"),
            "noeud": os.environ.get("VOIX_NOEUD", "")}
    # The libraries live in the node's cache, one folder per list of versions.
    deps = f"{CACHE}/deps/" + hashlib.sha256(json.dumps([catalogue["image"], catalogue["deps"]]).encode()).hexdigest()[:12]
    unit, set_unit = voix_cache.hf_unit(model["depot"]), f"jeux/{set_name}"
    voix_cache.cleanup(rules["jours_si_archive"], rules["jours_sinon"], spare=(unit, set_unit, os.path.relpath(deps, CACHE)))
    base["du_nas"] = voix_cache.restore(unit)
    voix_cache.restore(set_unit)
    if not os.path.exists(deps + "/ok"):
        log(f"installing {catalogue['deps']}")
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-cache-dir", "--root-user-action=ignore",
                        "--target", deps, *catalogue["deps"]], check=True)
        open(deps + "/ok", "w").close()
    voix_cache.touch(os.path.relpath(deps, CACHE))
    sys.path.insert(0, deps)
    os.environ.setdefault("HF_HOME", f"{CACHE}/hf")
    clips = load_set(set_name, catalogue)[:int(os.environ.get("VOIX_CLIPS") or 10**9)]
    if not clips:
        return result(**base, statut="echec", erreur="aucun clip dans ce jeu")
    import torch
    name, used_before, total = card()
    base.update(carte=name, carte_mio=total, occupe_avant_mio=used_before)
    if total - used_before < model.get("libre_min_mio", 0):
        return result(**base, statut="ne_rentre_pas",
                      erreur=f"{total - used_before} Mio libres, {model['libre_min_mio']} demandés")
    try:
        t = time.time()
        transcribe = ENGINES[model["adaptateur"]](model, torch)
        with torch.inference_mode():
            transcribe(read_wav(clips[0]["chemin"]))            # warm-up, not timed
        load_s = time.time() - t
        torch.cuda.reset_peak_memory_stats()
        rows, times, audio_s = [], [], 0.0
        with torch.inference_mode():
            for i, c in enumerate(clips):
                sound = read_wav(c["chemin"])
                torch.cuda.synchronize()
                t = time.perf_counter()
                hyp = transcribe(sound)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t)
                audio_s += len(sound) / RATE
                rows.append({"id": c["id"], "ref": c["dit"], "hyp": hyp.strip(), "cles": c["cles"],
                             "condition": c.get("condition", ""), "s": round(times[-1], 3)})
                if i % 50 == 0:
                    log(f"{i + 1}/{len(clips)} « {hyp.strip()[:70]} »")
        used_after = card()[1]
    except torch.OutOfMemoryError as e:
        return result(**base, statut="ne_rentre_pas", erreur=str(e)[:200])
    except Exception as e:  # an engine the library does not know: a result, not a crash
        log(f"failed: {type(e).__name__}: {e}")
        if "custom code" in str(e):
            # The bench never runs the code of a repository it found by itself.
            return result(**base, statut="non_supporte",
                          erreur="demande d'exécuter le code de son dépôt : à lire, puis un adaptateur à la main")
        return result(**base, statut="echec", erreur=f"{type(e).__name__}: {e}"[:300])
    times.sort()
    out = dict(base, statut="ok", **score(rows), audio_s=round(audio_s, 1), chargement_s=round(load_s, 1),
               delai_median_s=round(statistics.median(times), 3), delai_p90_s=round(times[int(len(times) * 0.9)], 3),
               temps_reel=round(audio_s / sum(times), 1),
               vram_pic_mio=round(torch.cuda.max_memory_reserved() / 2**20),
               vram_carte_mio=used_after - used_before, torch=torch.__version__)
    conditions = sorted({r["condition"] for r in rows} - {""})
    if len(conditions) > 1:
        out["par_condition"] = {c: score([r for r in rows if r["condition"] == c]) for c in conditions}
    voix_cache.touch(unit)
    voix_cache.touch(set_unit)
    if not model.get("decouvert"):
        # A model the watch found stays on the node, and goes with the cleanup.
        try:
            out["archive"] = voix_cache.keep(unit, rules["archive_max_go"])
            if set_name in catalogue["jeux"]:
                voix_cache.keep(set_unit, rules["archive_max_go"])
        except OSError as e:                              # the NAS: never costs the measurement
            log(f"archive failed: {e}")
            out["archive"] = f"échec : {e}"[:120]
    os.makedirs(f"{CACHE}/resultats", exist_ok=True)
    with open(f"{CACHE}/resultats/{time.strftime('%Y%m%d-%H%M%S')}-{model['id']}-{set_name}.json", "w") as f:
        json.dump({"resultat": out, "clips": rows}, f, ensure_ascii=False, indent=1)
    result(**out)


if __name__ == "__main__":
    main()
