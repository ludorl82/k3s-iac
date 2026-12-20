#!/usr/bin/env python3
"""pin.py: advance the private repo's pin on the public repo.

First step of the iac-gate CronJob in two-repo mode (labo
depots-publics-greffe-plan.md). The public repo holds the code; the private one,
which Argo CD deploys, pins it at a commit. Every run this clones the private
repo, moves the pin to the head of the public default branch
(bump_public_pin.py: every overlay it touches must still render) and pushes.
That push is what deploys a public commit.

Here and not in a Cronicle job on the console: this CronJob already holds the
one write key on the private repo, already has git, and its Kuma heartbeat
already fires on absence. No key is added anywhere.

A pin that cannot move (an overlay no longer renders on the new public commit)
is recorded once, as an empty commit with a `Pin-Refused: <sha>` trailer, and
paged once; the next runs see the trailer and stay quiet until the public head
moves again. Nothing is deployed in between: the pin stays where it was.

Env: GIT_REMOTE (the private repo), GATE_PUBLIC_REMOTE (the public one),
PIN_RENDER (default `kustomize build`), DRY_RUN. Exit 0 = moved, already there
or quietly refused before; 1 = refused now or could not push.
"""
import os
import re
import sys

import bump_public_pin as bump
import gate

WORK = os.environ.get("PIN_WRITE_DIR", "/work/pin-write")
RENDER = os.environ.get("PIN_RENDER", "kustomize build")
PUBLIC = os.environ.get("GATE_PUBLIC_REMOTE", "")


def g(*args, check=True):
    return gate.sh("git", "-C", WORK, *args, check=check)


def refused_before():
    out = g("log", "-50", "--format=%(trailers:key=Pin-Refused,valueonly)").stdout
    return {x.strip() for x in out.split() if x.strip()}


def push():
    for _ in (1, 2):
        if g("push", "-q", "origin", f"HEAD:{gate.BRANCH}", check=False).returncode == 0:
            return True
        g("fetch", "-q", "origin", gate.BRANCH)
        if g("rebase", "-q", f"origin/{gate.BRANCH}", check=False).returncode != 0:
            g("rebase", "--abort", check=False)
            return False
    return False


def main():
    slug = gate.repo_slug(PUBLIC)
    if not slug:
        gate.log("pin: GATE_PUBLIC_REMOTE is not a GitHub repo, nothing to do")
        return 0
    if os.path.isdir(WORK):
        gate.sh("rm", "-rf", WORK)
    r = gate.sh("git", "clone", "-q", "--depth", "50", "--branch", gate.BRANCH, gate.REMOTE, WORK, check=False)
    if r.returncode != 0:
        gate.log("pin: cannot clone the private repo, skipping this run:", r.stderr.strip()[-200:])
        return 0
    g("config", "user.name", gate.GIT_NAME)
    g("config", "user.email", gate.GIT_EMAIL)
    sha = bump.head_of(slug)
    if not sha:
        gate.log("pin: cannot read the head of", slug, "- skipping this run")
        return 0
    if sha in refused_before():
        gate.log(f"pin: {sha[:8]} was refused before, waiting for the public head to move")
        return 0
    code, msg = bump.bump(WORK, slug, sha, RENDER)
    gate.log("pin:", msg)
    if code == 0 and not g("status", "--porcelain").stdout.strip():
        return 0
    if gate.DRY_RUN:
        gate.log("pin: DRY_RUN, nothing committed")
        return code
    if code == 0:
        g("add", "-A")
        g("commit", "-q", "-m", f"pin: {slug} at {sha[:8]}", "-m", f"Public-Pin: {sha}")
        if not push():
            gate.log("pin: push failed twice")
            return 1
        return 0
    g("commit", "-q", "--allow-empty", "-m", f"pin: cannot move to {slug} {sha[:8]}",
      "-m", re.sub(r"\s+", " ", msg)[:400], "-m", f"Pin-Refused: {sha}")
    push()
    gate.ntfy("iac-gate: pin refused", f"{slug} {sha[:8]}\n{msg[:300]}\nNothing new is deployed until the public head moves.",
              priority="high", tags="pushpin")
    return 1


if __name__ == "__main__":
    sys.exit(main())
