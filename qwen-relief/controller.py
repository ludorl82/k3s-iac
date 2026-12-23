"""Runs the relief model only while qwen4 on bob does not answer.

The relief model holds 4.2 GB of a cluster card. It is needed when qwen4 is
unloaded (the model bench, a stop by hand) or when bob is down, and the card is
for the cluster the rest of the time (Ludo, 2026-12-23). So this loop asks
qwen4, from the cluster and never through anything on bob, whether it is there,
and sets the replicas of the Deployment `qwen-relief` to 1 or 0.

  - Up: qwen4 silent for ABSENT_S. 90 s, because a plain restart of qwen4 (a
    deploy) takes about 72 s and must not take the card.
  - Down: qwen4 there without a break for PRESENT_S, counted at the earliest
    from the moment the relief model was started. That is what lets the bench
    start it BEFORE it stops qwen4 (banc-modeles/veille.py): no gap, and no
    other signal between the two.

"There" is the question the site's Worker asks: an empty request, which
llama-server refuses with a 400 before it takes a slot. A server that is
loading says 503, so it is not there yet. A server that accepts questions and
never finishes them is not seen here; Kuma 107 tells that one.

Argo CD leaves the replicas alone (ignoreDifferences, k3s-iac-private).
Standard library only.
"""

import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

QWEN4_URL = os.environ.get("QWEN4_URL", "http://172.16.10.129:11434/v1/chat/completions")
ABSENT_S = int(os.environ.get("ABSENT_S", "90"))
PRESENT_S = int(os.environ.get("PRESENT_S", "600"))
READY_S = int(os.environ.get("READY_S", "300"))
TICK_S = 10
PUSH_EVERY_S = 60
SA = "/var/run/secrets/kubernetes.io/serviceaccount"
DEPLOYMENT = "/apis/apps/v1/namespaces/qwen-relief/deployments/qwen-relief"


class Decider:
    """What to do, from what is seen at each tick. No I/O, no clock."""

    def __init__(self):
        self.absent_since = None
        self.present_since = None
        self.up_since = None

    def step(self, now, present, replicas):
        """The replicas to set, or None to leave them."""
        if present:
            self.absent_since = None
            if self.present_since is None:
                self.present_since = now
        else:
            self.present_since = None
            if self.absent_since is None:
                self.absent_since = now
        if replicas == 0:
            self.up_since = None
        elif self.up_since is None:
            self.up_since = now

        if replicas == 0:
            if not present and now - self.absent_since >= ABSENT_S:
                return 1
        elif present and now - max(self.present_since, self.up_since) >= PRESENT_S:
            return 0
        return None

    def report(self, now, present, replicas, ready):
        """(status, message) for Kuma. Red only when the site has no model."""
        if present:
            return "up", "qwen4 répond" + (", la relève est encore allumée" if replicas else ", la relève est arrêtée")
        if ready:
            return "up", "qwen4 est absent, la relève répond"
        silent = int(now - self.absent_since) if self.absent_since is not None else 0
        if silent < ABSENT_S + READY_S:
            return "up", f"qwen4 est absent depuis {silent} s, la relève démarre"
        return "down", f"qwen4 est absent depuis {silent // 60} min et la relève n'est pas prête (carte occupée ? NAS ?)"


def qwen4_present():
    req = urllib.request.Request(QWEN4_URL, data=b"{}", method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5):
            return True
    except urllib.error.HTTPError as e:
        return e.code in (400, 422)
    except OSError:
        return False


def k8s(method, path, body=None):
    with open(f"{SA}/token") as f:
        token = f.read()
    req = urllib.request.Request(
        f"https://kubernetes.default.svc{path}", method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=15, context=ssl.create_default_context(cafile=f"{SA}/ca.crt")) as r:
        return json.loads(r.read())


def scale(replicas):
    k8s("PUT", f"{DEPLOYMENT}/scale", {
        "apiVersion": "autoscaling/v1", "kind": "Scale",
        "metadata": {"name": "qwen-relief", "namespace": "qwen-relief"},
        "spec": {"replicas": replicas}})


def push(status, message):
    url = os.environ.get("KUMA_PUSH_URL")
    if not url:
        return
    query = urllib.parse.urlencode({"status": status, "msg": message})
    try:
        urllib.request.urlopen(f"{url}?{query}", timeout=10).close()
    except OSError as e:
        log(f"Kuma push failed: {type(e).__name__}")


def log(message):
    print(message, flush=True)


def main():
    code = os.stat(__file__).st_mtime
    decider = Decider()
    pushed_at = None
    seen = None
    log(f"watching {QWEN4_URL}: up after {ABSENT_S} s of silence, down after {PRESENT_S} s of presence")
    while True:
        # The ConfigMap's name is fixed, so a new version rolls nothing: leave,
        # and the kubelet starts the container again on the new file.
        if os.stat(__file__).st_mtime != code:
            log("new version of this script: restarting")
            sys.exit(0)
        now = time.monotonic()
        present = qwen4_present()
        if present != seen:
            log(f"qwen4 {'answers' if present else 'does not answer'}")
            seen = present
        try:
            deployment = k8s("GET", DEPLOYMENT)
            replicas = deployment["spec"].get("replicas", 1)
            ready = bool(deployment.get("status", {}).get("readyReplicas"))
            want = decider.step(now, present, replicas)
            if want is not None:
                scale(want)
                log(f"relief model: {replicas} -> {want}")
            status, message = decider.report(now, present, replicas, ready)
        except OSError as e:
            log(f"Kubernetes API: {e}")
            status, message = "down", "l'API du cluster ne répond pas au contrôleur de la relève"
        if pushed_at is None or now - pushed_at >= PUSH_EVERY_S:
            push(status, message)
            pushed_at = now
        time.sleep(TICK_S)


if __name__ == "__main__":
    main()
