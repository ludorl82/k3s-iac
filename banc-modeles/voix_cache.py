"""The speech benches' files on their node: taken from the NAS first, copied
there after a good run, and cleaned up. Standard library only.

A « unit » is a folder under the node's cache (/cache), named by its path:
  hf/hub/models--<org>--<name>   a model loaded by transformers
  fichiers/<org>/<name>          the files of a model fetched one by one
  jeux/<name>                    a set of clips
  deps/<hash>, modeles/<id>      what can be rebuilt: never archived

The NAS copy lives under /archive/voix/<unit>, mounted only when the NAS
answers (veille_voix.py). A copy is complete once its « .complet » exists.

Hugging Face keeps a model as links: snapshots/<revision>/<file> points to
the model's blobs/, which points to a store shared by every model
(hf/hub/blobs). So the NAS copy follows the links and holds plain files
(the snapshots alone: enough to load a pinned revision), and deleting a
model here also drops what nothing points to any more in the shared store.
"""
import glob
import os
import shutil
import time

CACHE = os.environ.get("VOIX_CACHE", "/cache")
ARCHIVE = os.environ.get("VOIX_ARCHIVE", "/archive") + "/voix"
START = time.time()


def log(msg):
    print(f"[cache {time.time() - START:6.1f}s] {msg}", flush=True)


def hf_unit(repo):
    return "hf/hub/models--" + repo.replace("/", "--")


def nas():
    return os.path.isdir(os.path.dirname(ARCHIVE))


def archived(unit):
    return nas() and os.path.exists(f"{ARCHIVE}/{unit}/.complet")


def size(path):
    """Bytes behind a folder, links followed, each file counted once."""
    seen = {}
    for d, _, fs in os.walk(path):
        for f in fs:
            try:
                st = os.stat(os.path.join(d, f))
            except OSError:                               # a dangling link
                continue
            seen[(st.st_dev, st.st_ino)] = st.st_size
    return sum(seen.values())


def touch(unit):
    """Says the unit was used today: the cleanup counts from there."""
    if os.path.isdir(f"{CACHE}/{unit}"):
        with open(f"{CACHE}/{unit}/.utilise", "w"):
            pass


def restore(unit):
    """NAS -> node, when the node does not have it. True when it came from the NAS."""
    local = f"{CACHE}/{unit}"
    if os.path.exists(local) or not archived(unit):
        return False
    t = time.time()
    shutil.rmtree(local + ".part", ignore_errors=True)
    shutil.copytree(f"{ARCHIVE}/{unit}", local + ".part")
    os.remove(local + ".part/.complet")
    os.replace(local + ".part", local)
    log(f"{unit}: taken from the NAS ({size(local) / 1e9:.1f} GB in {time.time() - t:.0f} s)")
    return True


def keep(unit, max_gb):
    """Node -> NAS, once. Refuses past max_gb for the whole speech archive."""
    local, dest = f"{CACHE}/{unit}", f"{ARCHIVE}/{unit}"
    if not nas() or archived(unit) or not os.path.isdir(local):
        return False
    need, used = size(local), size(ARCHIVE) if os.path.isdir(ARCHIVE) else 0
    if used + need > max_gb * 1e9:
        log(f"{unit}: NOT archived, the speech archive would pass {max_gb} GB ({used / 1e9:.0f} used)")
        return False
    shutil.rmtree(dest + ".part", ignore_errors=True)
    shutil.rmtree(dest, ignore_errors=True)            # an interrupted copy
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    # copyfile, not copy2: the NAS squashes root and refuses chown and chmod.
    shutil.copytree(local, dest + ".part", copy_function=shutil.copyfile,
                    ignore=shutil.ignore_patterns(".utilise", "*.part", "*.tmp", "*.incomplete", "*.lock",
                                                  "blobs", ".no_exist"))
    os.replace(dest + ".part", dest)
    with open(dest + "/.complet", "w"):
        pass
    log(f"{unit}: archived on the NAS ({need / 1e9:.1f} GB)")
    return True


def units():
    return sorted(os.path.relpath(p, CACHE) for pattern in ("hf/hub/models--*", "fichiers/*/*", "jeux/*", "deps/*", "modeles/*")
                  for p in glob.glob(f"{CACHE}/{pattern}") if os.path.isdir(p) and not p.endswith(".part"))


def last_use(unit):
    path = f"{CACHE}/{unit}"
    marker = path + "/.utilise"
    return os.path.getmtime(marker if os.path.exists(marker) else path)


def drop_orphans(now):
    """The shared store of Hugging Face: what no model points to any more.
    A file of the last day is left alone: a download may be under way."""
    store = os.path.realpath(f"{CACHE}/hf/hub/blobs")
    wanted = {os.path.realpath(p) for p in glob.glob(f"{CACHE}/hf/hub/models--*/blobs/*") if os.path.islink(p)}
    freed = 0
    for d, _, fs in os.walk(store):
        for f in fs:
            path = os.path.join(d, f)
            if path not in wanted and now - os.path.getmtime(path) > 86400:
                freed += os.path.getsize(path)
                os.remove(path)
    if freed:
        log(f"shared store: {freed / 1e9:.1f} GB nothing pointed to any more")


def cleanup(days_archived, days_any, spare=(), now=None):
    """Deletes from the node what has not been used for a while: after
    days_archived when the NAS holds a copy, after days_any otherwise (a model
    the watch found, libraries, a NAS that was down). Never what `spare`
    names: tonight's own units."""
    now, gone = now or time.time(), []
    for unit in units():
        age = (now - last_use(unit)) / 86400
        if unit in spare or age <= (days_archived if archived(unit) else days_any):
            continue
        freed = size(f"{CACHE}/{unit}")
        shutil.rmtree(f"{CACHE}/{unit}")
        gone.append(unit)
        log(f"{unit}: deleted, unused for {age:.0f} days ({freed / 1e9:.1f} GB)")
    drop_orphans(now)
    for part in glob.glob(f"{CACHE}/*/*.part") + glob.glob(f"{CACHE}/*/*/*.part"):
        if now - os.path.getmtime(part) > 86400:        # a download nobody finished
            shutil.rmtree(part, ignore_errors=True)
    return gone
