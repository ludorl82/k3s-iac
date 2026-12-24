"""Before the server: the model and its default voice, at pinned revisions,
kept in the node's folder. Does nothing when they are there."""
import json
import os

import soundfile
from huggingface_hub import hf_hub_download, snapshot_download

CACHE = os.environ.get("VOIX_CACHE", "/cache")
MODEL = ("Qwen/Qwen3-TTS-12Hz-0.6B-Base", "5d83992436eae1d760afd27aff78a71d676296fc")
# The Québec French voice Trelis ships with its model (Apache 2.0), made to be
# imitated. Never a clip of someone picked from a corpus.
VOICE = ("Trelis/streaming-text-to-speech-1", "f5d1e571fd47726334678b5ac856e8992f6d8ed1", "fr-ca-male")


def main():
    mark = f"{CACHE}/modele/revision"
    if not os.path.exists(mark) or open(mark).read() != MODEL[1]:
        snapshot_download(MODEL[0], revision=MODEL[1], local_dir=f"{CACHE}/modele")
        with open(mark, "w") as f:
            f.write(MODEL[1])
    repo, revision, name = VOICE
    folder = f"{CACHE}/voix/{name}"
    if not os.path.exists(f"{folder}/reference.txt"):
        os.makedirs(folder, exist_ok=True)
        with open(hf_hub_download(repo, "voices/catalog.json", revision=revision)) as f:
            voice = next(v for v in json.load(f)["voices"] if v["id"] == name)
        sound, rate = soundfile.read(hf_hub_download(repo, voice["file"], revision=revision))
        soundfile.write(f"{folder}/reference.wav", sound, rate, subtype="PCM_16")
        with open(f"{folder}/reference.txt", "w", encoding="utf-8") as f:
            f.write(voice["ref_text"])
    print("ready", flush=True)


if __name__ == "__main__":
    main()
