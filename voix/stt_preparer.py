"""Before the transcription server: Cohere Transcribe 2 at its pinned revision,
kept in the node's folder. Taken from the NAS copy the speech bench made, from
Hugging Face when the NAS has not got it. Does nothing when it is there."""
import os
import shutil

CACHE = os.environ.get("STT_CACHE", "/cache")
# The NAS share holding the models, mounted read-only (stt-deployment.yaml).
NAS = os.environ.get("STT_NAS", "/nas")
# Apache 2.0, not gated (model card, checked 2026-12-24).
REPO, REVISION = "CohereLabs/cohere-transcribe-2.0", "e7a14c47621a0b2f905fe22e42f601ac0e218201"
# What transformers loads; the repository's test clips and FP8 scales are not used.
SKIP = ["tests/*", "assets/*", "fp8_scales.safetensors"]


def from_nas(dest):
    """True when the NAS copy (banc-modeles/voix_cache.py) was taken."""
    unit = f"{NAS}/voix/hf/hub/models--{REPO.replace('/', '--')}"
    source = f"{unit}/snapshots/{REVISION}"
    if not (os.path.exists(f"{unit}/.complet") and os.path.exists(f"{source}/model.safetensors")):
        return False
    shutil.copytree(source, dest, dirs_exist_ok=True, copy_function=shutil.copyfile)
    return True


def download(dest):
    from huggingface_hub import snapshot_download
    snapshot_download(REPO, revision=REVISION, local_dir=dest, ignore_patterns=SKIP)


def main():
    dest, mark = f"{CACHE}/modele", f"{CACHE}/modele/revision"
    if os.path.exists(mark) and open(mark).read() == REVISION:
        print("ready: the model is on the node", flush=True)
        return
    shutil.rmtree(dest, ignore_errors=True)          # another revision, or half a copy
    try:
        taken = from_nas(dest)
    except OSError as e:
        print(f"NAS copy failed: {e}", flush=True)
        shutil.rmtree(dest, ignore_errors=True)
        taken = False
    if not taken:
        download(dest)
    with open(mark, "w") as f:                       # last: says the copy is whole
        f.write(REVISION)
    print(f"ready: taken from {'the NAS' if taken else 'Hugging Face'}", flush=True)


if __name__ == "__main__":
    main()
