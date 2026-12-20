# Cronicle

The lab's scheduler (pod `cronicle`, stateless, data in S3). This directory
deploys the pod **and** describes its events.

## Events under git (since 2026-12-11)

| File | Role |
|---|---|
| `evenements/<title>.yaml` | one Cronicle event, field by field (except the metadata Cronicle rewrites by itself) |
| `categories.yaml` | the categories |
| `cronicle-iac.py` | export, compare, check `kustomization.yaml` |
| `kustomization.yaml` | the manifests + the `cronicle-iac` ConfigMap, mounted in the pod at `/iac` |

**The source is here.** To change an event: edit its file, open a PR, then make
the same change in Cronicle (UI or the `update_event` API). The daily check says
whether the two diverge; it never writes to Cronicle (an "apply" mode will come
later, once the drift has stayed clean for a few days).

**No secrets.** The API key that created an event (`api_key`) is not exported.
A Kuma push token is written `/api/push/JETON-KUMA`: the real one stays in the
event, and the comparison masks both sides the same way.

These files also feed the `auto:cronicle` table of `labo/current-state.md`
(nixos-iac `scripts/night/tables.py`, every night).

### Commands

```sh
# Compare, from the pod (reads the storage with storage-cli, read only):
python3 -I /iac/cronicle-iac.py compare --dir /iac

# Compare or re-export from a workstation, from the API:
#   get_schedule/v1 → schedule.json, get_categories/v1 → categories.json
python3 cronicle/cronicle-iac.py compare --dir cronicle --schedule schedule.json --categories categories.json
python3 cronicle/cronicle-iac.py export --dir cronicle --schedule schedule.json --categories categories.json

# Is every file of evenements/ in the ConfigMap?
python3 cronicle/cronicle-iac.py check-kustomization --dir cronicle --kustomization cronicle/kustomization.yaml
```

The former French names (`exporter`, `comparer`, `verifier-kustomization`,
`--dossier`) still work: the drift-check event below uses them.

To add an event: create it in Cronicle, re-export (or write its file with the id
Cronicle returned), add it to `kustomization.yaml`.

### The « Cronicle Drift Check » event

Category *Diagram pipeline*, every day at 05:55, in the pod. Kuma push probe
(25 h absence): green when identical, red naming the differences (the Kuma
message is in French). Script, as it is in Cronicle:

```sh
#!/bin/sh
# La logique est dans git : k3s-iac cronicle/cronicle-iac.py, monté en /iac.
set -u
PUSH="https://kuma.tptpt.in/api/push/JETON-KUMA"
apk add --no-cache python3 py3-yaml > /dev/null 2>&1 || true
cd /tmp && python3 -I /iac/cronicle-iac.py comparer --dossier /iac --kuma "$PUSH"
```

## Traps

- `storage-cli.js get` into a **pipe** stops at 64 KiB (Node exits before
  flushing the pipe): `cronicle-iac.py` writes into a temporary file.
- `timing: {}` = **every minute**; an "on demand" event carries
  `timing: false`.
