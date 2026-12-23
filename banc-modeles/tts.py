#!/usr/bin/env python3
"""The speech synthesis bench: one engine, one card, thirty sentences.

Runs in a disposable Job (voix-job.json). The question: which open engine can
speak Québec French on a gamer's card, fast enough for a voice assistant?

  VOIX_MODELE  an id of tts-catalogue.json
  VOIX_REFERENCE optional: a folder of /cache/voix holding reference.wav and
               reference.txt (what is said in it), in place of the catalogue's
               reference voice. Imitating someone's voice is that person's
               decision; such a clip is put on the node by hand and never
               goes into git.

Every sentence of tts-phrases.json is written to
/cache/syntheses/<model>[-<voice>]/<id>.wav with an <id>.json next to it: the
very layout stt.py reads as a set of clips. So intelligibility is measured by
the other bench (VOIX_JEU=<model>): what a transcriber hears back. The accent
is not measured: it is listened to.

The result comes out on ONE line « TTS-RESULTAT {json} ».
"""
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import voix_cache  # noqa: E402
from stt import UNITS, number  # noqa: E402  (standard library only)
CACHE = os.environ.get("TTS_CACHE", "/cache")
START = time.time()


def log(msg):
    print(f"[tts {time.time() - START:7.1f}s] {msg}", flush=True)


FETCHED = []     # the repositories this run took files from


def fetch(repo, revision, path):
    """One file of a Hugging Face repository, kept in the node's cache."""
    local = f"{CACHE}/fichiers/{repo}/{revision}/{path}"
    if repo not in FETCHED:
        FETCHED.append(repo)
        voix_cache.restore(f"fichiers/{repo}")
    if not os.path.exists(local):
        os.makedirs(os.path.dirname(local), exist_ok=True)
        log(f"downloading {repo}/{path}")
        urllib.request.urlretrieve(f"https://huggingface.co/{repo}/resolve/{revision}/{path}", local + ".tmp")
        os.replace(local + ".tmp", local)
    return local


def spell(text):
    """Numbers the way they are said, for an engine that reads digits badly
    (« nombres_en_lettres » in the catalogue): the job of a text normaliser
    in front of the engine."""
    digits = lambda m: " ".join(UNITS[int(c)] for c in m)
    t = re.sub(r"\b(\d{3}) (\d{3})-(\d{4})\b", lambda m: ", ".join(digits(g) for g in m.groups()), text)
    t = re.sub(r"\b(\d+)\s*h\s*(\d{2})\b", lambda m: f"{m[1]} heure{'s' if int(m[1]) > 1 else ''} {int(m[2])}", t)
    t = re.sub(r"\b(\d+)\s*h\b", lambda m: f"{m[1]} heure{'s' if int(m[1]) > 1 else ''}", t)
    t = re.sub(r"(\d+),(\d{2})\s*\$", lambda m: f"{m[1]} dollars et {int(m[2])}", t)
    t = re.sub(r"\s*\$", " dollars", t)
    t = re.sub(r"\s*%", " pour cent", t)
    t = re.sub(r"\b1er\b", "premier", t)
    t = re.sub(r"(\d+),(\d+)", lambda m: f"{m[1]} virgule {m[2]}", t)
    return re.sub(r"\d+", lambda m: number(int(m[0])), t)


def snapshot(repo, revision, dest, under=""):
    """Every file of a repository (or of one of its folders) into dest."""
    tree = json.load(urllib.request.urlopen(
        f"https://huggingface.co/api/models/{repo}/tree/{revision}/{under}?recursive=true", timeout=60))
    for f in tree:
        if f["type"] == "file" and not f["path"].startswith("voices/"):
            os.makedirs(os.path.dirname(f"{dest}/{f['path']}"), exist_ok=True)
            if not os.path.exists(f"{dest}/{f['path']}"):
                os.link(fetch(repo, revision, f["path"]), f"{dest}/{f['path']}")


def reference(catalogue):
    """(wav path, its transcript, a short name) of the voice to imitate."""
    own = os.environ.get("VOIX_REFERENCE")
    if own:
        with open(f"{CACHE}/voix/{own}/reference.txt") as f:
            return f"{CACHE}/voix/{own}/reference.wav", f.read().strip(), own
    v = catalogue["voix"]
    voices = json.load(open(fetch(v["depot"], v["revision"], "voices/catalog.json")))["voices"]
    voice = next(x for x in voices if x["id"] == v["id"])
    flac = fetch(v["depot"], v["revision"], voice["file"])
    wav = flac[:-5] + ".wav"
    if not os.path.exists(wav):
        import soundfile
        sound, rate = soundfile.read(flac)
        soundfile.write(wav, sound, rate, subtype="PCM_16")
    return wav, voice["ref_text"], ""


# --------------------------------------------------------------------------
# The engines: each returns a function text -> (samples, rate)
# --------------------------------------------------------------------------

def engine_f5(model, ref_wav, ref_text, torch):
    from f5_tts.api import F5TTS
    net = F5TTS(model="F5TTS_Base", ckpt_file=fetch(model["depot"], model["revision"], model["fichier"]),
                vocab_file=fetch(model["depot"], model["revision"], "vocab.txt"), device="cuda")

    def speak(text):
        wav, rate, _ = net.infer(ref_file=ref_wav, ref_text=ref_text, gen_text=text, show_info=lambda *a, **k: None)
        return wav, rate
    return speak


def engine_qwen3(model, ref_wav, ref_text, torch):
    from qwen_tts import Qwen3TTSModel
    # A fine-tune may ship without the audio decoder of its base: one folder
    # with both.
    folder = f"{CACHE}/modeles/{model['id']}"
    snapshot(model["depot"], model["revision"], folder)
    if model.get("decodeur"):
        snapshot(model["decodeur"], model.get("decodeur_revision", "main"), folder, "speech_tokenizer")
    net = Qwen3TTSModel.from_pretrained(folder, device_map="cuda:0", dtype=torch.bfloat16)
    prompt = net.create_voice_clone_prompt(ref_audio=ref_wav, ref_text=ref_text)

    def speak(text):
        wavs, rate = net.generate_voice_clone(text=text, language=model["langue"], voice_clone_prompt=prompt)
        return wavs[0], rate
    return speak


def engine_faster_qwen3(model, ref_wav, ref_text, torch):
    """The same weights on CUDA graphs, spoken by pieces: a generator, so the
    bench can time the first sound."""
    from faster_qwen3_tts import FasterQwen3TTS
    folder = f"{CACHE}/modeles/{model['id']}"
    snapshot(model["depot"], model["revision"], folder)
    if model.get("decodeur"):
        snapshot(model["decodeur"], model.get("decodeur_revision", "main"), folder, "speech_tokenizer")
    net = FasterQwen3TTS.from_pretrained(folder)

    def speak(text):
        for sound, rate, _ in net.generate_voice_clone_streaming(
                text=text, language=model["langue"], ref_audio=ref_wav, ref_text=ref_text,
                chunk_size=model.get("morceau", 8)):
            yield sound, rate
    return speak


ENGINES = {"f5": engine_f5, "qwen3": engine_qwen3, "faster-qwen3": engine_faster_qwen3}


def spoken(answer, start, clock=time.perf_counter):
    """(samples, rate, seconds to the first sound). An engine that answers in
    one piece is heard only once it is done."""
    if isinstance(answer, tuple):
        return answer[0], answer[1], clock() - start
    import numpy
    pieces, rate, first = [], 0, None
    for sound, rate in answer:
        if first is None:
            first = clock() - start
        pieces.append(numpy.asarray(sound).reshape(-1))
    if not pieces:
        raise RuntimeError("no sound")
    return numpy.concatenate(pieces), rate, first


def card_used():
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
    name, used, total = (x.strip() for x in out.split(","))
    return name, int(used), int(total)


def result(**fields):
    print("TTS-RESULTAT " + json.dumps(fields, ensure_ascii=False), flush=True)


def main():
    with open(os.path.join(HERE, "tts-catalogue.json")) as f:
        catalogue = json.load(f)
    with open(os.path.join(HERE, "tts-phrases.json")) as f:
        sentences = json.load(f)
    model = next(m for m in catalogue["modeles"] if m["id"] == os.environ["VOIX_MODELE"])
    base = {"modele": model["id"], "depot": model["depot"], "nombres_en_lettres": bool(model.get("nombres_en_lettres")), "jeu": sentences["jeu"], "date": time.strftime("%Y-%m-%d"),
            "noeud": os.environ.get("VOIX_NOEUD", ""), "licence": model.get("note", "")}
    if model.get("apt"):
        subprocess.run("apt-get update -qq && apt-get install -y -qq --no-install-recommends " + " ".join(model["apt"])
                       + " > /dev/null", shell=True, check=True)
    deps = f"{CACHE}/deps/" + hashlib.sha256(json.dumps([catalogue["image"], model["deps"]]).encode()).hexdigest()[:12]
    if not os.path.exists(deps + "/ok"):
        log(f"installing {model['deps']}")
        # `--target` does not see the image's torch, so pip brings its own:
        # the same version, so that both stay interchangeable.
        import importlib.metadata
        with open("/tmp/constraints.txt", "w") as f:
            f.write("torch==" + importlib.metadata.version("torch").split("+")[0] + "\n")
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-cache-dir", "--root-user-action=ignore",
                        "-c", "/tmp/constraints.txt", "--target", deps, *model["deps"]], check=True)
        open(deps + "/ok", "w").close()
    voix_cache.touch(os.path.relpath(deps, CACHE))
    voix_cache.touch(f"modeles/{model['id']}")
    sys.path.insert(0, deps)
    os.environ.setdefault("HF_HOME", f"{CACHE}/hf")
    import soundfile
    import torch
    ref_wav, ref_text, voice = reference(catalogue)
    name, used_before, total = card_used()
    base.update(carte=name, carte_mio=total, occupe_avant_mio=used_before, voix=voice or catalogue["voix"]["id"])
    out_dir = f"{CACHE}/syntheses/{model['id']}" + (f"-{voice}" if voice else "")
    os.makedirs(out_dir, exist_ok=True)
    try:
        t = time.time()
        speak = ENGINES[model["adaptateur"]](model, ref_wav, ref_text, torch)
        with torch.inference_mode():
            spoken(speak("Bonjour, ceci est un essai."), 0)      # warm-up, not timed
        load_s = time.time() - t
        torch.cuda.reset_peak_memory_stats()
        times, lengths, firsts = [], [], []
        for s in sentences["phrases"]:
            torch.cuda.synchronize()
            t = time.perf_counter()
            with torch.inference_mode():
                sound, rate, first = spoken(speak(spell(s["texte"]) if model.get("nombres_en_lettres") else s["texte"]), t)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
            firsts.append(first)
            lengths.append(len(sound) / rate)
            soundfile.write(f"{out_dir}/{s['id']}.wav", sound, rate, subtype="PCM_16")
            with open(f"{out_dir}/{s['id']}.json", "w") as f:
                json.dump({"id": s["id"], "dit": s["texte"], "condition": s["genre"], "duree": round(lengths[-1], 2),
                           "s": round(times[-1], 3), "premier_son_s": round(first, 3)}, f, ensure_ascii=False)
            log(f"{s['id']}: {lengths[-1]:.1f} s of speech in {times[-1]:.1f} s, first sound {first:.2f} s")
        used_after = card_used()[1]
    except torch.OutOfMemoryError as e:
        return result(**base, statut="ne_rentre_pas", erreur=str(e)[:200])
    except Exception as e:  # an engine that does not load: a result, not a crash
        import traceback
        traceback.print_exc()
        return result(**base, statut="echec", erreur=f"{type(e).__name__}: {e}"[:300])
    with open(os.path.join(HERE, "stt-catalogue.json")) as f:
        rules = json.load(f)["cache"]
    try:
        for repo in FETCHED:
            voix_cache.touch(f"fichiers/{repo}")
            voix_cache.keep(f"fichiers/{repo}", rules["archive_max_go"])
    except OSError as e:
        log(f"archive failed: {e}")
    result(**base, statut="ok", phrases=len(times), parole_s=round(sum(lengths), 1), chargement_s=round(load_s, 1),
           delai_median_s=round(statistics.median(times), 2), delai_max_s=round(max(times), 2),
           premier_son_median_s=round(statistics.median(firsts), 2), premier_son_max_s=round(max(firsts), 2),
           temps_reel=round(sum(lengths) / sum(times), 2), hz=rate,
           vram_pic_mio=round(torch.cuda.max_memory_reserved() / 2**20), vram_carte_mio=used_after - used_before,
           sortie=out_dir)


if __name__ == "__main__":
    main()
