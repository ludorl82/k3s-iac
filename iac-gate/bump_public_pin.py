#!/usr/bin/env python3
"""bump-public-pin.py: move the private overlay to a newer commit of the public repo.

For the day this repo is split in two (labo depots-publics-greffe-plan.md): the
public repo holds the code, the private one pins it at a commit and adds the
private values. This script advances that pin, in a clone of the PRIVATE repo:

  - kustomize remote bases   https://github.com/<owner>/<public>//<dir>?ref=<sha>
  - Argo CD Applications     repoURL of the public repo + targetRevision: <sha>

Then it renders every overlay it touched. If one no longer builds (the public
side renamed a file the overlay replaces, say), NOTHING is kept: the tree is put
back and the exit code is 1. A pin never moves to a commit the overlay cannot
render. On success the files are left modified; committing and pushing is the
caller's job (pin.py, a step of the iac-gate CronJob), so this file needs no
credential.

  bump_public_pin.py --repo . --public ludorl82/k3s-iac [--to <sha>] [--render CMD]

--to defaults to the head of the public default branch (git ls-remote, no
credential). --render is the command that builds one directory (default
`kubectl kustomize`); the tests replace it. Exit 0 = moved or already there,
1 = refused, 2 = could not tell. Standard library only.
"""
import argparse, os, re, shlex, subprocess, sys

SHA = r"[0-9a-f]{40}"


def patterns(public):
    p = re.escape(public)
    base = re.compile(r"(github\.com[:/]%s(?:\.git)?//[^?\s\"']*\?ref=)(%s)" % (p, SHA))
    app = re.compile(r"github\.com[:/]%s(?:\.git)?\s*$" % p, re.M)
    return base, app


def head_of(public):
    r = subprocess.run(["git", "ls-remote", "https://github.com/%s" % public, "HEAD"],
                       capture_output=True, text=True, timeout=60)
    m = re.match(SHA, r.stdout)
    return m.group(0) if r.returncode == 0 and m else None


def rewrite(text, public, sha):
    """The text with every pin of `public` moved to `sha`, and how many moved."""
    base, app = patterns(public)
    n = 0

    def one(m):
        nonlocal n
        n += m.group(2) != sha
        return m.group(1) + sha
    text = base.sub(one, text)
    # An Application manifest: only documents whose repoURL is the public repo.
    docs = re.split(r"(?m)^---\s*$", text)
    for i, d in enumerate(docs):
        if re.search(r"(?m)^\s*repoURL:\s*\S*", d) and app.search(
                "\n".join(l.split("repoURL:", 1)[1].strip() for l in d.splitlines() if "repoURL:" in l)):
            def rev(m):
                nonlocal n
                n += m.group(2) != sha
                return m.group(1) + sha
            docs[i] = re.sub(r"(?m)^(\s*targetRevision:\s*)(%s)\s*$" % SHA, rev, d)
    return "---".join(docs), n


def bump(repo, public, sha, render="kubectl kustomize"):
    """Move every pin of `public` in `repo` to `sha`. Returns (code, message):
    0 moved or already there, 1 refused (tree put back)."""
    changed, overlays = {}, set()
    for root, dirs, files in os.walk(repo):
        dirs[:] = [d for d in dirs if d != ".git"]
        for f in files:
            if not f.endswith((".yaml", ".yml")):
                continue
            path = os.path.join(root, f)
            old = open(path, encoding="utf-8").read()
            new, n = rewrite(old, public, sha)
            if n:
                changed[path] = old
                open(path, "w", encoding="utf-8").write(new)
                if f in ("kustomization.yaml", "kustomization.yml"):
                    overlays.add(root)
    if not changed:
        return 0, "already at %s" % sha[:7]
    for d in sorted(overlays):
        r = subprocess.run(shlex.split(render) + [d], capture_output=True, text=True)
        if r.returncode:
            for path, old in changed.items():
                open(path, "w", encoding="utf-8").write(old)
            return 1, "REFUSED, %s no longer renders at %s: %s" % (
                os.path.relpath(d, repo), sha[:7], r.stderr.strip()[:300])
    return 0, "%d file(s) moved to %s, %d overlay(s) render" % (len(changed), sha[:7], len(overlays))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--repo", default=".")
    a.add_argument("--public", required=True, help="owner/name of the public repo")
    a.add_argument("--to")
    a.add_argument("--render", default="kubectl kustomize")
    o = a.parse_args()
    sha = o.to or head_of(o.public)
    if not sha or not re.fullmatch(SHA, sha):
        print("bump-public-pin: cannot read the head of %s" % o.public, file=sys.stderr)
        return 2
    code, msg = bump(o.repo, o.public, sha, o.render)
    print("bump-public-pin: " + msg, file=sys.stderr if code else sys.stdout)
    return code


if __name__ == "__main__":
    sys.exit(main())
