"""The wake-word trainer: any word, from Google fr-CA voices, our real
recordings (eveil.tptpt.net) and negatives from the house.
Output: a microWakeWord model (the engine of the Voice PE and aria), its
manifest, the ESPHome YAML snippet and a report that says, with figures,
whether it does better than the current model.

The flow, for each requested word (mots/<mot>/demande.json, written by the
« Entraîner » button on the page, or EVEIL_MOT):

  1. preload, once and for all, into bob's cache (/cache):
     room echoes (MIT), background noise (AudioSet, FMA), microWakeWord's
     official negatives, read French speech (MLS);
  2. Google fr-CA synthesis: every voice, several spellings, speeds and
     pitches; cached, a word is never billed twice;
  3. inventory of the real recordings (NAS): 70 % training, 10 % validation,
     20 % held out for the final evaluation, by a stable fingerprint of the
     file (a recording never changes side from one training to the next);
  4. features: microWakeWord spectrograms, with noise, echo and
     the house ambience as background;
  5. training on ONE of bob's cards, once Ollama has been idle for
     5 minutes (Ludo's decision: a queue, never a forced pause);
  6. evaluation with pymicro-wakeword on the raw audio, as on the device:
     the « Ok Bob » missed per person, false detections per hour on
     the house ambience and on French speech, for the new
     model AND the current one; the threshold and the three Voice
     PE sensitivities are chosen from the false-detections-per-hour target;
  7. delivery to the NAS, modeles/<mot>/<version>/. The current model is
     never replaced here: installing it remains a separate step.

Started by Cronicle (« Entraîner les mots d'éveil »): kubectl create job
--from=cronjob/mots-eveil-entrainer. Nothing to do = exits in a few seconds.
"""

import argparse
import datetime as dt
import hashlib
import io
import json
import logging
import math
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import deque
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("entraineur")

DATA = Path(os.environ.get("EVEIL_DONNEES", "/donnees"))
CACHE = Path(os.environ.get("EVEIL_CACHE", "/cache"))
GOOGLE_KEY = os.environ.get("EVEIL_GOOGLE_CLE", "").strip()
KUMA_PUSH = os.environ.get("EVEIL_KUMA_PUSH", "").strip()
RATE = 16000
REFRACTORY_S = 1.0  # after a detection, the device goes quiet (refractory)
# A clip ends ~0.15 s after the word, but the model answers 0.1 to 0.3 s after
# the end of the word and needs N outputs in a row: measured with nothing after
# it, a word that was heard counted as missed (2026-12-24). On the device the
# microphone keeps going: this silence is added after each short clip.
SILENCE_AFTER_S = 1.0

HF = "https://huggingface.co/datasets"
SOURCES = {
    # name: (url, licence, role)
    "rir": (f"{HF}/davidscripka/MIT_environmental_impulse_responses", "CC BY 4.0", "échos de pièce"),
    "audioset": (f"{HF}/agkphysics/AudioSet/resolve/main/data/bal_train/09.parquet", "CC BY 4.0 (étiquettes) ; audio YouTube", "bruits de fond"),
    "fma": (f"{HF}/mchl914/fma_xsmall/resolve/main/fma_xs.zip", "CC variées, dont NC", "musique de fond"),
    "negatifs_officiels": (f"{HF}/kahrendt/microwakeword/resolve/main/", "voir le dépôt de kahrendt", "négatifs officiels de microWakeWord"),
    "mls_fr": (f"{HF}/facebook/multilingual_librispeech/resolve/main/french/", "CC BY 4.0", "parole française lue"),
}
OFFICIAL_NEGATIVES = ["speech", "dinner_party", "dinner_party_eval", "no_speech"]


# --- Small helpers ----------------------------------------------------------------


def fingerprint(text, n=12):
    return hashlib.sha256(text.encode()).hexdigest()[:n]


def split_of(path):
    """entrainement | validation | test, stable for a given file."""
    h = int(hashlib.sha256(Path(path).name.encode()).hexdigest()[:8], 16) % 100
    return "test" if h < 20 else "validation" if h < 30 else "entrainement"


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def download(url, target):
    target = Path(target)
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    log.info("downloading %s", url)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            os.replace(part, target)
            return target
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            log.warning("failed (%s), retrying", e)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"téléchargement impossible : {url}")


def read_audio(source):
    """float32 mono at 16 kHz, from a path or from bytes (wav, flac, mp3…)."""
    import soundfile as sf
    from scipy.signal import resample_poly

    data, rate = sf.read(io.BytesIO(source) if isinstance(source, bytes) else str(source),
                         dtype="float32", always_2d=True)
    audio = data.mean(axis=1)
    if rate != RATE:
        g = math.gcd(int(rate), RATE)
        audio = resample_poly(audio, RATE // g, int(rate) // g).astype(np.float32)
    return audio


def write_wav(path, audio):
    from scipy.io import wavfile

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(path), RATE, (np.clip(audio, -1, 1) * 32767).astype(np.int16))


def is_done(folder):
    return (Path(folder) / ".fait").exists()


def mark_done(folder):
    Path(folder).mkdir(parents=True, exist_ok=True)
    (Path(folder) / ".fait").write_text(dt.datetime.now().isoformat())


# --- 1. Preload -------------------------------------------------------------------


def preload(light=False):
    """Everything that does not depend on the word, in /cache. Idempotent."""
    rir = CACHE / "rir"
    if not is_done(rir):
        api = "https://huggingface.co/api/datasets/davidscripka/MIT_environmental_impulse_responses/tree/main/16khz"
        with urllib.request.urlopen(api, timeout=60) as r:
            files = [x["path"] for x in json.load(r) if x["path"].endswith(".wav")]
        for f in files:
            download(f"{SOURCES['rir'][0]}/resolve/main/{f}", rir / Path(f).name)
        mark_done(rir)

    fma = CACHE / "fond" / "fma"
    if not is_done(fma):
        z = download(SOURCES["fma"][0], CACHE / "brut" / "fma_xs.zip")
        with zipfile.ZipFile(z) as zf:
            for name in zf.namelist():
                if name.endswith(".mp3"):
                    try:
                        write_wav(fma / (Path(name).stem + ".wav"), read_audio(zf.read(name)))
                    except Exception as e:  # a damaged mp3 blocks nothing
                        log.warning("fma %s skipped: %s", name, e)
        mark_done(fma)

    if not light:
        audioset = CACHE / "fond" / "audioset"
        if not is_done(audioset):
            # One tenth of « balanced » (~490 clips of 10 s). The dataset has
            # been Parquet since autumn 2026 (the .tar files are gone: 404 on
            # 2026-11-04). Background only: without it, the music (FMA) and
            # the house ambience are enough, so a failure does not block.
            try:
                import pyarrow.parquet as pq

                p = download(SOURCES["audioset"][0], CACHE / "brut" / "audioset_bal_train_09.parquet")
                n = 0
                for batch in pq.ParquetFile(p).iter_batches(columns=["video_id", "audio"], batch_size=32):
                    for vid, a in zip(batch.column("video_id").to_pylist(), batch.column("audio").to_pylist()):
                        try:
                            write_wav(audioset / f"{vid}.wav", read_audio(a["bytes"]))
                            n += 1
                        except Exception as e:
                            log.warning("audioset %s skipped: %s", vid, e)
                if n == 0:
                    raise RuntimeError("no readable clip")
                mark_done(audioset)
                log.info("audioset: %d clips", n)
            except Exception as e:
                log.warning("AudioSet unavailable, background without it: %s", e)

        for name in OFFICIAL_NEGATIVES:
            d = CACHE / "negatifs" / name
            if not is_done(d):
                z = download(SOURCES["negatifs_officiels"][0] + f"{name}.zip", CACHE / "brut" / f"{name}.zip")
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(CACHE / "negatifs")
                mark_done(d)

    # Read French speech (MLS, different speakers from one part to the next):
    #   entrainement + entrainement_plus (~40 h) to learn not to react;
    #   selection (6 h from another chunk) to choose between the variants;
    #   eval + test (dev and test, ~20 h) to measure and set the threshold.
    # 8.5 h only allowed one false detection to prove 0.5/h
    # (2026-11-04); 20 h allow 7. In light mode: « 1_hours » only.
    parts = [("entrainement", "1_hours" if light else "9_hours", None), ("eval", "1_hours" if light else "dev", None)]
    if not light:
        parts += [("entrainement_plus", "train-00000-of-00034", None), ("selection", "train-00033-of-00034", 6.0),
                  ("test", "test-00000-of-00001", None)]
    for part, filename, max_hours in parts:
        d = CACHE / "parole_fr" / part
        if not is_done(d):
            import pyarrow.parquet as pq

            if "-of-" not in filename:
                filename += "-00000-of-00001"
            p = download(SOURCES["mls_fr"][0] + f"{filename}.parquet", CACHE / "brut" / f"mls_fr_{filename}.parquet")
            seconds = 0.0
            for i, a in enumerate(x for batch in pq.ParquetFile(p).iter_batches(columns=["audio"], batch_size=64)
                                  for x in batch.column("audio").to_pylist()):
                if max_hours and seconds >= max_hours * 3600:
                    break
                if light and part == "eval" and i % 2 == 0:
                    continue
                if light and part == "entrainement" and i % 2 == 1:
                    continue
                try:
                    audio = read_audio(a["bytes"])
                    write_wav(d / f"{i:06d}.wav", audio)
                    seconds += len(audio) / RATE
                except Exception as e:
                    log.warning("mls %d skipped: %s", i, e)
            mark_done(d)
            if "train-" in filename:
                p.unlink(missing_ok=True)  # 500 MB of parquet, already converted


# --- 2. Google fr-CA synthesis ----------------------------------------------------

GOOGLE = "https://texttospeech.googleapis.com/v1"


def google(method, path, body=None):
    url = f"{GOOGLE}/{path}{'&' if '?' in path else '?'}key={urllib.parse.quote(GOOGLE_KEY)}"
    req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def fr_ca_voices():
    cache = CACHE / "synthese" / "voix-fr-CA.json"
    voices = read_json(cache)
    if not voices or time.time() - cache.stat().st_mtime > 7 * 86400:
        voices = sorted(v["name"] for v in google("GET", "voices?languageCode=fr-CA").get("voices", [])
                        if "fr-CA" in v.get("languageCodes", []))
        write_json(cache, voices)
    return voices


def spellings(phrase, variants):
    """The phrase and its spellings, with the punctuation that changes the intonation."""
    out = []
    for base in [phrase, *variants]:
        words = base.split()
        out += [base, base + ".", base + " !", base + " ?"]
        if len(words) > 1:
            out.append(words[0] + ", " + " ".join(words[1:]))
    return list(dict.fromkeys(out))


def synthesize(text, voice, speed, pitch):
    """The WAV of one synthesis, from the cache if we already paid for it."""
    target = CACHE / "synthese" / "clips" / f"{fingerprint(f'{voice}|{text}|{speed}|{pitch}', 20)}.wav"
    if target.exists():
        return target
    config = {"audioEncoding": "LINEAR16", "sampleRateHertz": RATE, "speakingRate": speed}
    if pitch:
        config["pitch"] = pitch
    body = {"input": {"text": text}, "voice": {"languageCode": "fr-CA", "name": voice}, "audioConfig": config}
    try:
        r = google("POST", "text:synthesize", body)
    except urllib.error.HTTPError as e:
        if e.code == 400 and pitch:  # some voices (Chirp) refuse the pitch
            return synthesize(text, voice, speed, 0)
        if e.code == 429:
            time.sleep(30)
            return synthesize(text, voice, speed, pitch)
        log.warning("synthesis refused (%s): %s %r", e.code, voice, text)
        return None
    import base64

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_bytes(base64.b64decode(r["audioContent"]))
    os.replace(tmp, target)
    return target


def synthesis(card, trial=False):
    """{"positif": [paths], "negatif": [paths], "voix": n, "caracteres": n}"""
    if not GOOGLE_KEY:
        log.warning("no Google key: no synthetic voices (real recordings only)")
        return {"positif": [], "negatif": [], "voix": 0, "caracteres": 0}
    voices = fr_ca_voices()
    if trial:
        voices = voices[:4]
    pos, neg, characters = [], [], 0
    for v in voices:
        chirp = "Chirp" in v
        for text in spellings(card["phrase"], card.get("variantes", [])):
            for speed in (0.9, 1.0, 1.15):
                for pitch in ((0,) if chirp else (-2.0, 0, 2.0)):
                    c = synthesize(text, v, speed, pitch)
                    characters += len(text)
                    if c:
                        pos.append(c)
        for text in card.get("negatifs_proches", []):
            c = synthesize(text, v, 1.0, 0)
            characters += len(text)
            if c:
                neg.append(c)
    log.info("synthesis: %d voices, %d positives, %d near negatives", len(voices), len(pos), len(neg))
    return {"positif": sorted(set(pos)), "negatif": sorted(set(neg)), "voix": len(voices), "caracteres": characters}


# --- 3. Inventory of the real recordings ------------------------------------------


def inventory(word):
    def wavs(pattern):
        return sorted(DATA.glob(pattern))

    real_pos = wavs(f"prises/{word}/*/positif/*.wav")
    real_neg = wavs(f"prises/{word}/*/negatif/*.wav")
    ambience = wavs("ambiance/*/*/*.wav")
    others = [p for p in wavs("prises/*/*/positif/*.wav") if p.parts[-4] != word]
    by_speaker = {}
    for p in real_pos:
        by_speaker.setdefault(p.parts[-3], []).append(p)
    return {"reel_pos": real_pos, "reel_neg": real_neg, "ambiance": ambience, "autres_mots": others,
            "par_locuteur": by_speaker}


def split_paths(paths):
    s = {"entrainement": [], "validation": [], "test": []}
    for p in paths:
        s[split_of(p)].append(p)
    return s


# --- 4. Features (microWakeWord spectrograms) ------------------------------------


class OurClips:
    """What SpectrogramGeneration expects from a Clips object: a generator
    audio_generator(split, repeat). We avoid microwakeword.audio.clips, which
    pulls in the datasets library and its torchcodec trap (July 2026)."""

    def __init__(self, parts, min_duration_s=None):
        self.parts = parts  # {"train": [...], "validation": [...], "test": [...]}
        self.min_duration_s = min_duration_s

    def audio_generator(self, split=None, repeat=1):
        paths = self.parts.get(split, []) if split else [p for v in self.parts.values() for p in v]
        for _ in range(repeat):
            for p in paths:
                try:
                    audio = read_audio(p)
                except Exception as e:
                    log.warning("%s unreadable: %s", p, e)
                    continue
                if self.min_duration_s:
                    n = int(self.min_duration_s * RATE)
                    while len(audio) < n:
                        audio = np.concatenate([audio, audio])
                yield audio


def stub_clips():
    """microwakeword.audio.spectrograms imports microwakeword.audio.clips, which
    imports audio_metadata and datasets for the Clips class alone, which we
    do not use (OurClips replaces it). Two empty modules are enough: we
    install neither datasets nor its torchcodec trap."""
    import types

    for name in ("audio_metadata", "datasets"):
        if name not in sys.modules:
            try:
                __import__(name)
            except ImportError:
                sys.modules[name] = types.ModuleType(name)


def make_augmenter(backgrounds, rir):
    stub_clips()
    from microwakeword.audio.augmentation import Augmentation

    return Augmentation(
        augmentation_duration_s=3.2,
        augmentation_probabilities={
            "SevenBandParametricEQ": 0.1, "TanhDistortion": 0.1, "PitchShift": 0.1,
            "BandStopFilter": 0.1, "AddColorNoise": 0.1, "AddBackgroundNoise": 0.75,
            "Gain": 1.0, "RIR": 0.5,
        },
        impulse_paths=[str(rir)],
        background_paths=[str(f) for f in backgrounds],
        background_min_snr_db=-5,
        background_max_snr_db=10,
        min_jitter_s=0.195,
        max_jitter_s=0.205,
    )


def write_mmap(folder, generator):
    from mmap_ninja.ragged import RaggedMmap

    folder = Path(folder)
    if folder.exists():
        shutil.rmtree(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    n = {"n": 0}

    def count():
        for x in generator:
            n["n"] += 1
            yield x

    RaggedMmap.from_generator(out_dir=str(folder), sample_generator=count(), batch_size=100, verbose=False)
    return n["n"]


def build_dataset(root, name, parts, aug, repetitions=(2, 1, 1), ambient=False):
    """Writes training/validation/testing for this dataset; returns the count per part.
    ambient: long audio without augmentation, cut up to measure
    false detections (validation_ambient / testing_ambient)."""
    stub_clips()
    from microwakeword.audio.spectrograms import SpectrogramGeneration

    counts = {}
    clips = OurClips(parts)
    for part, key, rep in (("training", "train", repetitions[0]), ("validation", "validation", repetitions[1]),
                           ("testing", "test", repetitions[2])):
        if not parts.get(key):
            continue
        if ambient and part != "training":
            gen = SpectrogramGeneration(clips=clips, augmenter=None, step_ms=10, split_spectrogram_duration_s=3.0)
            out = Path(root) / name / f"{part}_ambient" / f"{name}_mmap"
        elif aug is None:
            # Long audio, without augmentation: the whole spectrogram, which
            # training truncates at random (truncation_strategy random).
            gen = SpectrogramGeneration(clips=clips, augmenter=None, step_ms=10)
            out = Path(root) / name / part / f"{name}_mmap"
        else:
            slide = 10 if part != "testing" else 1
            gen = SpectrogramGeneration(clips=clips, augmenter=aug, step_ms=10, slide_frames=slide)
            out = Path(root) / name / part / f"{name}_mmap"
        counts[part] = write_mmap(out, gen.spectrogram_generator(split=key, repeat=rep))
    log.info("features %s: %s", name, counts)
    return counts


def parts_of(paths):
    s = split_paths(paths)
    return {"train": s["entrainement"], "validation": s["validation"], "test": s["test"]}


# --- 5. bob's GPU, as a queue ----------------------------------------------------


def gpus():
    """[(index, util %, memory used MiB, memory free MiB)]"""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30, check=True).stdout
    return [tuple(int(x) for x in line.split(",")) for line in out.strip().splitlines()]


def outside_bench_window(max_duration_h):
    """The model bench stops Ollama at night (Cronicle 03:30, for up to ~2 h):
    a training run must neither overlap it nor mistake the idleness it
    causes for inactivity. In Montreal time, like Cronicle:
    the container runs in UTC (the window fell at 22:15–01:30, 2026-11-04)."""
    from zoneinfo import ZoneInfo

    now = dt.datetime.now(ZoneInfo("America/Toronto"))
    bench_start = now.replace(hour=3, minute=15, second=0, microsecond=0)
    bench_end = now.replace(hour=6, minute=30, second=0, microsecond=0)
    expected_end = now + dt.timedelta(hours=max_duration_h)
    if bench_start <= now <= bench_end:
        return False
    if now < bench_start < expected_end:
        return False
    return True


def wait_for_gpu(memory_mib, idle_s=300, max_wait_h=8.0, max_duration_h=2.0):
    """The index of the card to take, once Ollama has been idle for
    idle_s: every card under 10 % utilisation, and the 27B
    still loaded (at least 15 GB in all; otherwise the bench has
    stopped it). Then the card with the most free memory, if it has enough."""
    start, quiet_since = time.monotonic(), None
    while time.monotonic() - start < max_wait_h * 3600:
        try:
            c = gpus()
        except (subprocess.SubprocessError, OSError, ValueError) as e:
            raise RuntimeError(f"nvidia-smi : {e}")
        busy = any(u >= 10 for _, u, _, _ in c)
        ollama_loaded = sum(m for _, _, m, _ in c) >= 15000
        if busy or not ollama_loaded or not outside_bench_window(max_duration_h):
            quiet_since = None
        elif quiet_since is None:
            quiet_since = time.monotonic()
        elif time.monotonic() - quiet_since >= idle_s:
            index, _, _, free = max(c, key=lambda x: x[3])
            if free >= memory_mib + 512:
                log.info("GPU: card %d (%d MiB free), after %d s idle", index, free, idle_s)
                return index
            log.info("GPU: not enough free memory (%d MiB, %d needed)", free, memory_mib + 512)
            quiet_since = None
        time.sleep(15)
    raise RuntimeError(f"GPU jamais libre en {max_wait_h} h")


# --- 6. Training ------------------------------------------------------------------

LAUNCHER = """
import os, runpy, sys, types
for name in ("audio_metadata", "datasets"):  # see stub_clips() in entrainer.py
    try:
        __import__(name)
    except ImportError:
        sys.modules[name] = types.ModuleType(name)
import tensorflow as tf
limit = int(os.environ.get("EVEIL_TF_MEMOIRE_MIO", "0"))
for g in tf.config.list_physical_devices("GPU"):
    if limit:
        tf.config.set_logical_device_configuration(g, [tf.config.LogicalDeviceConfiguration(memory_limit=limit)])
# microWakeWord's validation passes a whole dataset (numpy) to model.evaluate:
# Keras copies it in one block onto the card, and with the 27B next to it there
# are only 3 to 4 GB (« Dst tensor is not initialized », 2026-11-04). Same
# computation, in batches, from the CPU: the dataset stays in RAM, only the
# batches go to the card. NOT from_generator: TensorFlow keeps every generator
# in a global registry, with the whole dataset, and one more copy stayed behind
# at each validation (OOMKilled at 20 GiB at step 2000, 2026-11-04).
import numpy as np, keras
_evaluate = keras.Model.evaluate
def _evaluate_in_batches(self, x=None, y=None, batch_size=None, **kw):
    if isinstance(x, np.ndarray):
        with tf.device("/CPU:0"):
            batches = tf.data.Dataset.from_tensor_slices((x, y)).batch(batch_size or 32)
        return _evaluate(self, batches, **kw)
    return _evaluate(self, x, y, batch_size=batch_size, **kw)
keras.Model.evaluate = _evaluate_in_batches
sys.argv = ["model_train_eval"] + sys.argv[1:]
runpy.run_module("microwakeword.model_train_eval", run_name="__main__")
"""


# The variants tried at each training run; the best one on the selection set
# (never on the test set) is delivered. The spectrograms are built once.
#   base        : the recipe;
#   prudent     : negatives count twice as much (fewer false detections);
#   vraies_voix : our real recordings drawn twice as often.
VARIANTS = [
    {"nom": "base", "poids_negatif": 20, "poids_reels": 3.0},
    {"nom": "prudent", "poids_negatif": 40, "poids_reels": 3.0},
    {"nom": "vraies_voix", "poids_negatif": 20, "poids_reels": 6.0},
]
DEFAULT_STEPS = 50000
HOURS_PER_VARIANT = 0.8  # 10,000 steps = 0.15 h on bob (2026-11-04), with the validations


def phases(steps):
    """Three stages: learn (60 %), refine (30 %), polish without masking
    (10 %). 10,000 steps at a constant rate swung from 3 to 300 false
    detections per hour from one validation to the next (2026-11-04)."""
    a, b = int(steps * 0.6), int(steps * 0.3)
    return [a, b, steps - a - b]


def train_model(workdir, datasets, steps, gpu, memory_mib, variant):
    datasets = [dict(j, sampling_weight=variant["poids_reels"]) if Path(j["features_dir"]).name == "positifs_reels" else j
                for j in datasets]
    config = {
        "window_step_ms": 10,
        "train_dir": str(workdir / f"modele-{variant['nom']}"),
        "features": datasets,
        "training_steps": phases(steps),
        "positive_class_weight": [1],
        "negative_class_weight": [variant["poids_negatif"]],
        "learning_rates": [0.001, 0.0005, 0.0001],
        "batch_size": 128,
        # Spectrogram masking (SpecAugment): with a hundred or so
        # real recordings, the model learns them by heart without it.
        "time_mask_max_size": [5, 5, 0], "time_mask_count": [2, 2, 0],
        "freq_mask_max_size": [5, 5, 0], "freq_mask_count": [2, 2, 0],
        "eval_step_interval": max(100, steps // 100),
        "clip_duration_ms": 1500,
        "target_minimization": 0.9,
        "minimization_metric": None,
        "maximization_metric": "average_viable_recall",
    }
    import yaml

    params = workdir / f"training_parameters-{variant['nom']}.yaml"
    params.write_text(yaml.safe_dump(config, allow_unicode=True))
    (workdir / "lanceur.py").write_text(LAUNCHER)
    env = dict(os.environ, EVEIL_TF_MEMOIRE_MIO=str(memory_mib),
               CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu))
    cmd = [sys.executable, str(workdir / "lanceur.py"),
           "--training_config", str(params),
           "--train", "1", "--restore_checkpoint", "1",
           "--test_tf_nonstreaming", "0", "--test_tflite_nonstreaming", "0",
           "--test_tflite_nonstreaming_quantized", "0", "--test_tflite_streaming", "0",
           "--test_tflite_streaming_quantized", "1", "--use_weights", "best_weights",
           "mixednet", "--pointwise_filters", "64,64,64,64", "--repeat_in_block", "1, 1, 1, 1",
           "--mixconv_kernel_sizes", "[5], [7,11], [9,15], [23]", "--residual_connection", "0,0,0,0",
           "--first_conv_filters", "32", "--first_conv_kernel_size", "5", "--stride", "3"]
    start = time.monotonic()
    subprocess.run(cmd, check=True, env=env, cwd=str(workdir))
    tflite = Path(config["train_dir"]) / "tflite_stream_state_internal_quant" / "stream_state_internal_quant.tflite"
    if not tflite.exists():
        raise RuntimeError("l'entraînement n'a pas produit de modèle")
    return tflite, (time.monotonic() - start) / 3600


# --- 7. Evaluation, on the raw audio, like the device -----------------------------


# The threshold IS the device's. ESPHome (micro_wake_word, 2026.8) keeps the
# last N model outputs as bytes (0 to 255) and triggers when their
# SUM exceeds level × N, level = int(probability_cutoff × 255):
#   detected = sum > probability_cutoff_ * sliding_window_size_
# So levels above 0.99 exist: 253 (≈ 0.992) and 254 (≈ 0.996);
# 255 would never trigger. And the window N is a second lever: a brief
# spike on speech does not fill 8 outputs in a row, a real
# « Ok Bob » does. We measure the whole grid (N, level) and choose.
WINDOWS = (5, 6, 7, 8, 10)
LEVELS = np.arange(128, 255)  # 0.50 to 0.996; never lower
STEP_S = 0.03  # one inference every 30 ms (stride 3 × 10 ms)


def threshold_of_level(level):
    """What the device displays (probability_cutoff_ / 255)."""
    return round(int(level) / 255, 3)


def manifest_cutoff(level):
    """The float whose int(× 255) gives back exactly this level."""
    return round((int(level) + 0.5) / 255, 4)


def manifest(word, phrase, level, filename, window=5):
    # No empty « website »: ESPHome 2026.8 reads it as a URL and rejects
    # the whole firmware (« Expected a file scheme or a URL scheme with host »).
    return {
        "type": "micro",
        "wake_word": phrase,
        "author": "labo (mots-eveil : voix Google fr-CA + vraies prises de la maison)",
        "model": filename,
        "trained_languages": ["fr"],
        "version": 2,
        "micro": {
            "probability_cutoff": manifest_cutoff(level),
            "feature_step_size": 10,
            "sliding_window_size": int(window),
            "tensor_arena_size": 40000,
            "minimum_esphome_version": "2024.7.0",
        },
    }


def manifest_setting(model_json):
    micro = read_json(model_json)["micro"]
    return int(micro.get("sliding_window_size", 5)), int(float(micro["probability_cutoff"]) * 255)


class Listener:
    """A model's raw outputs on some audio, as bytes like on the
    device, through pymicro-wakeword."""

    def __init__(self, model_json):
        from pymicro_wakeword import MicroWakeWord, MicroWakeWordFeatures

        self.Features = MicroWakeWordFeatures
        self.model = MicroWakeWord.from_config(Path(model_json))
        # pymicro-wakeword returns the average of the last sliding_window_size
        # outputs. window_sums() applies the window itself, so keep only the
        # last output here: smoothing twice hides the short spikes that do
        # trigger the device.
        self.model.sliding_window_size = 1
        self.model._probabilities = deque(maxlen=1)

    def output_bytes(self, audio):
        pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()
        self.model.reset()
        raw = []
        for f in self.Features().process_streaming(pcm):
            p = self.model.process_streaming_prob(f)
            if p is None or (p == 0.0 and len(self.model._features) != 0):
                continue
            raw.append(p)
        scale = float(getattr(self.model, "output_scale", 1 / 256)) or 1 / 256
        zero = int(getattr(self.model, "output_zero_point", 0))
        return np.clip(np.rint(np.asarray(raw, dtype=np.float64) / scale) + zero, 0, 255).astype(np.int32)


def with_silence(audio):
    """The clip, followed by the silence that leaves the model time to answer."""
    return np.concatenate([audio, np.zeros(int(SILENCE_AFTER_S * RATE), dtype=audio.dtype)])


def window_sums(outputs, window):
    if len(outputs) < window:
        return np.zeros(1, dtype=np.int64)
    return np.convolve(outputs, np.ones(window, dtype=np.int64), mode="valid")


def count_per_level(s, window):
    """For each level: the triggers, with the refractory period."""
    holdoff = int(REFRACTORY_S / STEP_S)
    idx = np.flatnonzero(s > LEVELS[0] * window)
    vals = s[idx]
    counts = np.zeros(len(LEVELS), dtype=int)
    for k, level in enumerate(LEVELS):
        sel = idx[vals > level * window]
        if not len(sel):
            break  # higher up, even fewer
        n, last = 0, -10 ** 9
        for i in sel:
            if i - last > holdoff:
                n += 1
                last = i
        counts[k] = n
    return counts


def measure(model_json, eval_set, windows=WINDOWS):
    """For one model and each window: the highest sum of each
    positive, and the triggers on the long audio at each level."""
    e = Listener(model_json)
    f_ = [str(n) for n in windows]
    out = {"fenetres": [int(n) for n in windows], "positifs": {}, "proches": {n: [] for n in f_}, "long": {}}
    for group, paths in eval_set["positifs"].items():
        out["positifs"][group] = {n: [] for n in f_}
        for p in paths:
            o = e.output_bytes(with_silence(read_audio(p)))
            for n in windows:
                out["positifs"][group][str(n)].append(int(window_sums(o, n).max()))
    for p in eval_set["proches"]:
        o = e.output_bytes(with_silence(read_audio(p)))
        for n in windows:
            out["proches"][str(n)].append(int(window_sums(o, n).max()))
    for group, paths in eval_set["long"].items():
        hours, counts = 0.0, {n: np.zeros(len(LEVELS), dtype=int) for n in f_}
        for p in paths:
            audio = read_audio(p)
            hours += len(audio) / RATE / 3600
            o = e.output_bytes(audio)
            for n in windows:
                counts[str(n)] += count_per_level(window_sums(o, n), n)
        out["long"][group] = {"heures": hours, "comptes": {n: c.tolist() for n, c in counts.items()}}
    return out


def summarize(m, window, level):
    f, k = str(window), int(np.flatnonzero(LEVELS == level)[0])
    threshold = level * int(window)
    missed = {g: (sum(1 for x in v[f] if x <= threshold), len(v[f])) for g, v in m["positifs"].items()}
    longs = {g: (d["comptes"][f][k], d["heures"]) for g, d in m["long"].items()}
    tot_n = sum(n for n, _ in longs.values())
    tot_h = sum(h for _, h in longs.values())
    near = (sum(1 for x in m["proches"][f] if x > threshold), len(m["proches"][f]))
    return {"fenetre": int(window), "cran": int(level), "seuil": threshold_of_level(level), "rates": missed, "longs": longs,
            "fa_h": (tot_n / tot_h) if tot_h else None, "proches": near}


def _long_totals(m, window):
    hours = sum(d["heures"] for d in m["long"].values())
    counts = np.sum([d["comptes"][str(window)] for d in m["long"].values()], axis=0) if m["long"] \
        else np.zeros(len(LEVELS), dtype=int)
    return hours, counts


def choose_thresholds(m, target, window):
    """The level, for the chosen window: the lowest (the most « Ok Bob »
    heard) whose upper bound on false detections meets the target. The
    bound is cautious: (n + 3) / hours, since 0 detections in H hours only
    proves about 3/H per hour (95 %). With no proof possible, the highest
    level (254), and the report says so. The three Voice
    PE sensitivities: half the target (slightly), the target, double (very)."""
    hours, counts = _long_totals(m, window)

    def lowest(max_fa):
        for level, n in zip(LEVELS, counts):
            if hours and (n + 3) / hours <= max_fa:
                return int(level), True
        return int(LEVELS[-1]), False

    main_level, proven = lowest(target)
    slightly, _ = lowest(target / 2)
    very, _ = lowest(2 * target)
    return {"fenetre": int(window), "principal": main_level, "peu": max(slightly, main_level), "moyen": main_level,
            "tres": min(very, main_level), "heures": hours, "prouve": proven,
            "heures_pour_prouver": 3 / target if target else None}


def best_per_window(m, target):
    """For each window: the lowest level whose MEASURED false detections
    meet the target, and what it hears. Real recordings first,
    averaged over the people (each counts the same), then the synthesis, then
    fewer false detections, then the smallest window (faster)."""
    out = []
    for window in m["fenetres"]:
        hours, counts = _long_totals(m, window)
        level = int(LEVELS[-1])
        for c, n in zip(LEVELS, counts):
            if hours and n / hours <= target:
                level = int(c)
                break
        r = summarize(m, window, level)
        real = [1 - n / t for g, (n, t) in r["rates"].items() if g != "synthèse" and t]
        synth = [1 - n / t for g, (n, t) in r["rates"].items() if g == "synthèse" and t]
        score = (float(np.mean(real)) if real else 0.0, float(np.mean(synth)) if synth else 0.0,
                 -(r["fa_h"] or 0.0), -int(window))
        out.append({"fenetre": int(window), "cran": level, "seuil": threshold_of_level(level), "note": score,
                    "entendus_reels": score[0], "entendus_synthese": score[1], "fa_h": r["fa_h"], "heures": hours,
                    "rates": r["rates"]})
    return out


def selection_score(m, target):
    """To choose a variant and its window, on the selection set: the best
    setting of the grid (the cautious bound would be no use there: 6 h would
    not be enough, and all the variants are judged alike)."""
    grid = best_per_window(m, target)
    best = max(grid, key=lambda x: x["note"])
    return dict(best, grille=[{k: v for k, v in g.items() if k != "rates"} for g in grid])


# --- 8. The report and the delivery -----------------------------------------------


def pct(n, total):
    return f"{100 * n / total:.0f} %" if total else "—"


def summary_row(name, r):
    missed = " · ".join(f"{g} {pct(n, t)} ({n}/{t})" for g, (n, t) in sorted(r["rates"].items()))
    fa = "—" if r["fa_h"] is None else f"{r['fa_h']:.2f}"
    return (f"| {name} | {r['seuil']:.3f} (cran {r['cran']}, fenêtre {r['fenetre']}) | {missed or '—'} | {fa} | "
            f"{r['proches'][0]}/{r['proches'][1]} |")


def voice_pe_yaml(word, thresholds, json_url):
    s = threshold_of_level
    return f"""# Le mot d'éveil {word}, à AJOUTER aux mots officiels (sans !remove : la
# sélection « Wake word » de HA reste valide, voir labo history).
# Crans tels que l'appareil les compare : déclenche si la somme des
# {thresholds['fenetre']} dernières sorties (octets) dépasse cran × {thresholds['fenetre']}.
micro_wake_word:
  models:
    - model: {json_url}
      id: {word}
      sliding_window_size: {thresholds['fenetre']}

select:
  - id: !extend wake_word_sensitivity   # sa lambda nomme les mots officiels : on ajoute le nôtre
    on_value:
      - lambda: |-
          if (x == "Slightly sensitive") {{ id({word}).set_probability_cutoff({thresholds['peu']}); }}   // {s(thresholds['peu']):.3f}
          else if (x == "Moderately sensitive") {{ id({word}).set_probability_cutoff({thresholds['moyen']}); }}   // {s(thresholds['moyen']):.3f}
          else if (x == "Very sensitive") {{ id({word}).set_probability_cutoff({thresholds['tres']}); }}   // {s(thresholds['tres']):.3f}
"""


def grid_table(grid, title):
    lines = ["", f"## {title}", "",
             "Pour chaque fenêtre, le cran le plus bas dont les fausses détections mesurées tiennent la cible.", "",
             "| Fenêtre | Cran | Seuil | Vraies prises entendues | Synthèse entendue | Fausses détections / h |",
             "|---|---|---|---|---|---|"]
    for g in grid:
        fa = "—" if g["fa_h"] is None else f"{g['fa_h']:.2f}"
        lines.append(f"| {g['fenetre']} | {g['cran']} | {g['seuil']:.3f} | {pct(g['entendus_reels'], 1)} | "
                     f"{pct(g['entendus_synthese'], 1)} | {fa} |")
    return lines


def report_md(word, card, version, inv, synth, counts, thresholds, new, current, gpu_hours, sources, variants=()):
    lines = [
        f"# {card['phrase']} — entraînement {version}",
        "",
        f"Cible : **{card.get('cible_fausses_detections_h', 0.5)} fausse détection par heure** au plus.",
        "",
        "## Résultat sur des prises jamais entendues à l'entraînement",
        "",
        "| Modèle | Seuil | « Ok Bob » ratés, par personne | Fausses détections / h | Phrases proches qui déclenchent |",
        "|---|---|---|---|---|",
        summary_row("nouveau", new),
    ]
    if current:
        lines.append(summary_row("actuel", current))
    lines += ["", f"Heures de son long mesurées : {thresholds['heures']:.2f} h "
              f"({', '.join(f'{g} {h:.2f} h' for g, (_, h) in new['longs'].items())})."]
    if not thresholds["prouve"]:
        lines += ["", f"**Attention : pas assez d'heures pour prouver la cible** (il en faut au moins "
                  f"{thresholds['heures_pour_prouver']:.0f} sans fausse détection). Le seuil est mis au plus prudent ; "
                  "enregistrer plus d'ambiance, puis réentraîner."]
    if current:
        better = []
        for g, (n, t) in new["rates"].items():
            if g in current["rates"] and t:
                na, ta = current["rates"][g]
                better.append(n / t <= na / ta if ta else True)
        fa_ok = current["fa_h"] is None or (new["fa_h"] is not None and new["fa_h"] <= max(current["fa_h"], card.get("cible_fausses_detections_h", 0.5)))
        if not thresholds["prouve"]:
            verdict = "**non concluant** : trop peu d'heures de son long pour fixer le seuil"
        elif better and all(better) and fa_ok:
            verdict = "**meilleur ou égal partout**"
        else:
            verdict = "**pas meilleur partout** : lire le tableau avant de l'installer"
        lines += ["", f"Verdict face au modèle actuel : {verdict}."]
    lines += [
        "",
        "## Variantes essayées (jugées sur la sélection, pas sur le test)",
        "",
        "| Variante | Poids des négatifs | Poids des vraies prises | Fenêtre | Seuil | Vraies prises entendues | Synthèse entendue | Fausses détections / h | Heures-GPU |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for v in variants:
        s = v["selection"]
        fa = "—" if s["fa_h"] is None else f"{s['fa_h']:.2f}"
        lines.append(f"| {v['nom']}{' (livrée)' if v.get('livree') else ''} | {v['poids_negatif']} | {v['poids_reels']} | "
                     f"{s['fenetre']} | {s['seuil']:.3f} | {pct(s['entendus_reels'], 1)} | {pct(s['entendus_synthese'], 1)} | {fa} | {v['heures_gpu']:.2f} |")
    if variants:
        lines += ["", f"Sélection : {variants[0]['selection']['heures']:.2f} h de son long, et les prises de validation."]
        delivered = next((v for v in variants if v.get("livree")), variants[0])
        lines += grid_table(delivered["selection"]["grille"], f"Fenêtre glissante de « {delivered['nom']} » (sur la sélection)")
    lines += [
        "",
        "## Sensibilités pour le Voice PE",
        "",
        f"Fenêtre glissante : {thresholds['fenetre']} sorties.",
        "",
        f"- Peu sensible : cran {thresholds['peu']} ({threshold_of_level(thresholds['peu']):.3f}, la moitié de la cible)",
        f"- Moyennement sensible : cran {thresholds['moyen']} ({threshold_of_level(thresholds['moyen']):.3f}, la cible)",
        f"- Très sensible : cran {thresholds['tres']} ({threshold_of_level(thresholds['tres']):.3f}, deux fois la cible)",
        "",
        "## Ce qui a servi",
        "",
        f"- Synthèse Google fr-CA : {synth['voix']} voix, {len(synth['positif'])} prises du mot, "
        f"{len(synth['negatif'])} phrases proches ({synth['caracteres']} caractères facturés, avant cache).",
        f"- Vraies prises du mot : {len(inv['reel_pos'])} "
        f"({', '.join(f'{k} {len(v)}' for k, v in sorted(inv['par_locuteur'].items())) or 'aucune'}).",
        f"- Vraies phrases proches : {len(inv['reel_neg'])} ; ambiance de la maison : {len(inv['ambiance'])} morceaux ; "
        f"prises des autres mots (comme négatifs) : {len(inv['autres_mots'])}.",
        f"- Spectrogrammes : {json.dumps(counts, ensure_ascii=False)}",
        f"- Heures-GPU : {gpu_hours:.2f}",
        "",
        "## Sources et licences",
        "",
    ]
    lines += [f"- {s['nom']} : {s['role']} — {s['licence']}" for s in sources]
    lines += ["", "Usage privé de la maison. Installer ce modèle est un geste à part (README)."]
    return "\n".join(lines) + "\n"


# --- The whole thing --------------------------------------------------------------


def eval_sets(inv, synth, amb, trial=False):
    """The selection set (validation recordings, 6 h of speech, validation
    ambience) to choose; the test set (test recordings, ~20 h of speech,
    test ambience) to measure and set the level."""
    def build(part, long):
        e = {
            "positifs": {**{k: [p for p in v if split_of(p) == part] for k, v in inv["par_locuteur"].items()},
                         "synthèse": [p for p in synth["positif"] if split_of(p) == part][:300]},
            "proches": [p for p in synth["negatif"] + inv["reel_neg"] if split_of(p) == part],
            "long": long,
        }
        e["positifs"] = {k: v for k, v in e["positifs"].items() if v}
        e["long"] = {k: v for k, v in e["long"].items() if v}
        return e

    pf = lambda part: sorted((CACHE / "parole_fr" / part).glob("*.wav"))
    selection = build("validation", {"maison": amb["validation"],
                                     "parole_fr": pf("eval")[:30] if trial else pf("selection")})
    test = build("test", {"maison": amb["test"], "parole_fr": pf("eval")[:60] if trial else pf("eval") + pf("test")})
    return selection, test


def remeasure(word, version, trial=False):
    """Remeasures an already delivered model with the (window, level) grid,
    without retraining: window chosen on the selection set, level on the test
    set. Writes remesure.md, remesure.json, <mot>.remesure.json (manifest) and
    voice-pe.remesure.yaml next to the model; touches nothing else."""
    card = read_json(DATA / "mots" / word / "fiche.json")
    folder = DATA / "modeles" / word / version
    j = folder / f"{word}.json"
    if not card or not j.exists():
        raise RuntimeError(f"no card or no model {folder}")
    preload(light=trial)
    synth = synthesis(card, trial=trial)
    inv = inventory(word)
    amb = split_paths(inv["ambiance"])
    target = float(card.get("cible_fausses_detections_h", 0.5))
    selection, test = eval_sets(inv, synth, amb, trial)
    m_sel = measure(j, selection)
    score = selection_score(m_sel, target)
    window = score["fenetre"]
    m_test = measure(j, test)
    thresholds = choose_thresholds(m_test, target, window)
    new = summarize(m_test, window, thresholds["principal"])
    before_n, before_level = manifest_setting(j)
    before = summarize(m_test, before_n, before_level) if before_n in m_test["fenetres"] and before_level in LEVELS else None
    current = None
    current_json = DATA / "modeles" / word / "actuel" / f"{word}.json"
    if current_json.exists():
        n_c, l_c = manifest_setting(current_json)
        current = summarize(measure(current_json, test, (n_c,)), n_c, l_c)
    test_grid = best_per_window(m_test, target)
    lines = [f"# {card['phrase']} — remesure de {version}", "",
             "Le même modèle, mesuré comme l'appareil le compare : somme des N dernières sorties en octets "
             "contre cran × N (ESPHome micro_wake_word).", "",
             "## Sur le test", "",
             "| Modèle | Réglage | « Ok Bob » ratés, par personne | Fausses détections / h | Phrases proches qui déclenchent |",
             "|---|---|---|---|---|", summary_row("remesuré", new)]
    if before:
        lines.append(summary_row("tel que livré", before))
    if current:
        lines.append(summary_row("actuel", current))
    lines += ["", f"Heures de son long : {thresholds['heures']:.2f} h. Cible "
              f"{'**prouvée**' if thresholds['prouve'] else '**pas prouvée**'} ((n + 3) / h ≤ {target})."]
    lines += grid_table(score["grille"], "Fenêtre glissante, sur la sélection (c'est elle qui choisit)")
    lines += grid_table(test_grid, "Fenêtre glissante, sur le test (à titre indicatif)")
    lines += ["", "## Sensibilités pour le Voice PE", "",
              f"Fenêtre {window} ; peu sensible cran {thresholds['peu']}, moyennement {thresholds['moyen']}, très {thresholds['tres']}.", ""]
    (folder / "remesure.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(folder / "remesure.json", {"version": version, "seuils": thresholds, "remesure": new, "tel_que_livre": before,
                                          "actuel": current, "selection": score, "grille_test": test_grid,
                                          "mesures_brutes": {"selection": m_sel, "test": m_test}})
    write_json(folder / f"{word}.remesure.json",
               manifest(word, card["phrase"], thresholds["principal"], f"{word}.tflite", window))
    (folder / "voice-pe.remesure.yaml").write_text(voice_pe_yaml(word, thresholds, f"/config/models/{word}.json"), encoding="utf-8")
    log.info("remeasure of %s:\n%s", folder, "\n".join(lines))
    return folder


def train_word(word, trial=False, steps=None, no_gpu=False):
    card = read_json(DATA / "mots" / word / "fiche.json")
    if not card:
        raise RuntimeError(f"pas de fiche pour {word}")
    version = dt.datetime.now().strftime("%Y%m%d-%H%M")
    workdir = CACHE / "travail" / word / version
    workdir.mkdir(parents=True, exist_ok=True)
    log.info("== %s (%s), version %s", word, card["phrase"], version)
    try:
        return _train_word(word, card, version, workdir, trial, steps, no_gpu)
    finally:
        # The workdir holds a copy of the ambience and spectrograms
        # drawn from our voices: never left on bob's disk, even after a
        # failure (EVEIL_GARDER_TRAVAIL=1 only for debugging).
        if os.environ.get("EVEIL_GARDER_TRAVAIL") != "1":
            shutil.rmtree(workdir.parent, ignore_errors=True)


def _train_word(word, card, version, workdir, trial, steps, no_gpu):

    preload(light=trial)
    synth = synthesis(card, trial=trial)
    inv = inventory(word)
    if not synth["positif"] and not inv["reel_pos"]:
        raise RuntimeError("ni synthèse ni vraies prises : rien à apprendre")

    amb = split_paths(inv["ambiance"])
    backgrounds = [CACHE / "fond" / "fma"]
    if (CACHE / "fond" / "audioset").exists():
        backgrounds.append(CACHE / "fond" / "audioset")
    if amb["entrainement"]:
        # The house ambience is ALSO the background for the positives: the model
        # learns « Ok Bob » over our table and our TV.
        d = workdir / "fond_maison"
        d.mkdir(exist_ok=True)
        for p in amb["entrainement"]:
            target = d / f"{p.parts[-3]}-{p.name}"
            if not target.exists():
                shutil.copyfile(p, target)
        backgrounds.append(d)
    aug = make_augmenter(backgrounds, CACHE / "rir")

    feat = workdir / "caracteristiques"
    counts, datasets = {}, []

    def add(name, paths_or_parts, truth, weight, truncation, aug_=aug, reps=(2, 1, 1), ambient=False):
        parts = paths_or_parts if isinstance(paths_or_parts, dict) else parts_of(paths_or_parts)
        if not any(parts.values()):
            return
        counts[name] = build_dataset(feat, name, parts, aug_, reps, ambient)
        datasets.append({"features_dir": str(feat / name), "sampling_weight": weight, "penalty_weight": 1.0,
                         "truth": truth, "truncation_strategy": truncation, "type": "mmap"})

    add("positifs_synthese", synth["positif"], True, 2.0, "truncate_start")
    # Real recordings weigh more: 6 augmented repetitions, weight 3.
    add("positifs_reels", inv["reel_pos"], True, 3.0, "truncate_start", reps=(6, 1, 1))
    add("proches", synth["negatif"] + inv["reel_neg"], False, 3.0, "truncate_start")
    add("autres_mots", inv["autres_mots"], False, 2.0, "truncate_start")
    add("ambiance_maison", {"train": amb["entrainement"], "validation": amb["validation"]}, False, 8.0,
        "random", aug_=None, reps=(1, 1, 1), ambient=True)
    speech = sorted((CACHE / "parole_fr" / "entrainement").glob("*.wav")) + \
        sorted((CACHE / "parole_fr" / "entrainement_plus").glob("*.wav"))
    add("parole_fr", {"train": speech}, False, 5.0, "random", aug_=None, reps=(1, 1, 1))
    for name in OFFICIAL_NEGATIVES:
        d = CACHE / "negatifs" / name
        if d.exists():
            datasets.append({"features_dir": str(d), "sampling_weight": 0.0 if name == "dinner_party_eval" else (5.0 if name == "no_speech" else 10.0),
                             "penalty_weight": 1.0, "truth": False,
                             "truncation_strategy": "split" if name == "dinner_party_eval" else "random", "type": "mmap"})

    target = float(card.get("cible_fausses_detections_h", 0.5))
    selection, eval_set = eval_sets(inv, synth, amb, trial)

    # The variants, on the same card, one after the other. Each one first checks
    # that it will finish before the bench; otherwise we keep the ones already done.
    variants = VARIANTS[:1] if trial else VARIANTS
    steps = steps or (300 if trial else DEFAULT_STEPS)
    memory = int(os.environ.get("EVEIL_TF_MEMOIRE_MIO", "3000"))
    gpu = None if no_gpu else wait_for_gpu(memory, max_duration_h=HOURS_PER_VARIANT * len(variants) + 0.3)
    done, gpu_hours = [], 0.0
    for v in variants:
        if done and not no_gpu and not outside_bench_window(HOURS_PER_VARIANT):
            log.info("variant %s skipped: it would overlap the model bench", v["nom"])
            continue
        tfl, h = train_model(workdir, datasets, steps, gpu, memory, v)
        gpu_hours += h
        j = workdir / f"candidat-{v['nom']}.json"
        shutil.copyfile(tfl, workdir / f"candidat-{v['nom']}.tflite")
        write_json(j, manifest(word, card["phrase"], LEVELS[0], f"candidat-{v['nom']}.tflite"))
        done.append(dict(v, heures_gpu=h, tflite=workdir / f"candidat-{v['nom']}.tflite",
                         selection=selection_score(measure(j, selection), target)))
        log.info("variant %s: %s", v["nom"], done[-1]["selection"])
    chosen = max(done, key=lambda v: v["selection"]["note"])
    chosen["livree"] = True
    window = chosen["selection"]["fenetre"]
    log.info("variant delivered: %s, window %d", chosen["nom"], window)

    # Evaluation: the new model and the current one, on the same audio (eval_set).

    out = DATA / "modeles" / word / version
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(chosen["tflite"], out / f"{word}.tflite")
    write_json(out / f"{word}.json", manifest(word, card["phrase"], LEVELS[0], f"{word}.tflite"))
    m_new = measure(out / f"{word}.json", eval_set, (window,))
    thresholds = choose_thresholds(m_new, target, window)
    write_json(out / f"{word}.json", manifest(word, card["phrase"], thresholds["principal"], f"{word}.tflite", window))
    new = summarize(m_new, window, thresholds["principal"])

    current = None
    current_json = DATA / "modeles" / word / "actuel" / f"{word}.json"
    if current_json.exists():
        current_n, current_level = manifest_setting(current_json)
        current = summarize(measure(current_json, eval_set, (current_n,)), current_n, current_level)

    sources = [{"nom": "Google Cloud Text-to-Speech fr-CA", "role": "voix de synthèse", "licence": "conditions de Google Cloud (sortie = données du client)"},
               {"nom": "vraies prises de la maison", "role": "positifs, phrases proches, ambiance", "licence": "privé, la maison"}]
    sources += [{"nom": k, "role": v[2], "licence": v[1]} for k, v in SOURCES.items()
                if k != "audioset" or (CACHE / "fond" / "audioset").exists()]
    variant_summary = [{k: v for k, v in x.items() if k != "tflite"} for x in done]
    report = report_md(word, card, version, inv, synth, counts, thresholds, new, current, gpu_hours, sources,
                       variant_summary)
    (out / "rapport.md").write_text(report, encoding="utf-8")
    write_json(out / "rapport.json", {"version": version, "seuils": thresholds, "nouveau": new, "actuel": current,
                                      "mesures_brutes": m_new, "heures_gpu": gpu_hours, "sources": sources,
                                      "comptes": counts, "fiche": card, "variantes": variant_summary})
    (out / "voice-pe.yaml").write_text(voice_pe_yaml(word, thresholds, f"/config/models/{word}.json"), encoding="utf-8")
    write_json(DATA / "mots" / word / "dernier.json", {"version": version, "quand": dt.datetime.now().isoformat(),
                                                       "seuil": threshold_of_level(thresholds["principal"]),
                                                       "cran": thresholds["principal"], "fenetre": window,
                                                       "fa_h": new["fa_h"]})
    (DATA / "mots" / word / "demande.json").unlink(missing_ok=True)
    log.info("delivered: %s\n%s", out, report)
    return out


def pending_requests():
    if os.environ.get("EVEIL_MOT"):
        return [os.environ["EVEIL_MOT"]]
    return sorted(p.parent.name for p in DATA.glob("mots/*/demande.json"))


def kuma(status, message):
    if not KUMA_PUSH:
        return
    try:
        q = urllib.parse.urlencode({"status": status, "msg": message[:200]})
        urllib.request.urlopen(f"{KUMA_PUSH}?{q}", timeout=10).read()
    except Exception as e:
        log.warning("Kuma: %s", e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--essai", action="store_true", help="small and fast: 4 voices, 300 steps, light preload")
    ap.add_argument("--pas", type=int, help="number of training steps")
    ap.add_argument("--sans-gpu", action="store_true", help="CPU only, without waiting for a card")
    ap.add_argument("--precharger", action="store_true", help="only the preload")
    ap.add_argument("--remesurer", metavar="VERSION", help="remeasure modeles/<mot>/VERSION with the grid (EVEIL_MOT)")
    args = ap.parse_args()
    random.seed(0)
    if args.remesurer:
        remeasure(os.environ.get("EVEIL_MOT", "ok_bob"), args.remesurer, trial=args.essai)
        return
    if args.precharger:
        preload(light=args.essai)
        return
    words = pending_requests()
    if not words:
        log.info("no training request")
        kuma("up", "aucune demande")
        return
    failures = []
    for word in words:
        try:
            train_word(word, trial=args.essai, steps=args.pas, no_gpu=args.sans_gpu)
        except Exception as e:
            log.exception("failed for %s", word)
            failures.append(f"{word}: {e}")
            write_json(DATA / "mots" / word / "dernier.json", {"echec": str(e), "quand": dt.datetime.now().isoformat()})
    kuma("down" if failures else "up", "; ".join(failures) or f"livré : {', '.join(words)}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
