#!/usr/bin/env python3
"""Make a push monitor ring when its job stopped coming and Kuma did not notice.

WHY THIS EXISTS. A push monitor is supposed to go red when no heartbeat
arrives within its interval. Kuma arms that check with a timer, and after
every start it waits ONE WHOLE INTERVAL before the first check of a push
monitor (server/model/monitor.js, "Delay Push Type"). Kuma restarts at least
every Sunday (the weekly system updates reboot its node) and at each upgrade:

  * a weekly monitor (interval 7-8 days) is never checked at all. Found on
    2026-12-21: « L — L'allure des dessins » had missed its Sunday run, its
    8 days were over, and the monitor was still green;
  * a daily monitor is checked up to 26 h after the restart, whatever the age
    of its last heartbeat.

So an absence can stay green for as long as Kuma keeps restarting. This job
closes that hole from outside Kuma's timers: every hour it reads Kuma's own
database (read only) and, for each active push monitor whose LAST heartbeat is
"up" and older than its interval plus a grace, pushes a "down" to that
monitor's own push URL. The alert is then Kuma's, on the monitor's own name,
through the usual notification; the job's next real "up" clears it.

It never touches a monitor whose last heartbeat is already down, pending or
in maintenance (Kuma knows), nor a paused one. It writes nothing but those
pushes, and one "up" to its own monitor (found by name) at the end of a run,
so a watcher that stops is itself an absence.
"""
import datetime as dt
import os
import sqlite3
import sys
import urllib.parse
import urllib.request

UP = 1
GRACE_S = int(os.environ.get("ABSENCE_GRACE_S", "900"))
DB = os.environ.get("KUMA_DB", "/data/kuma.db")
BASE = os.environ.get("KUMA_URL", "http://uptime-kuma.kuma.svc")
SELF_NAME = os.environ.get("ABSENCE_MONITOR", "Kuma : absences des sondes push")

QUERY = """
SELECT m.id, m.name, m.interval, m.push_token,
       (SELECT h.status FROM heartbeat h WHERE h.monitor_id = m.id
         ORDER BY h.time DESC LIMIT 1),
       (SELECT h.time FROM heartbeat h WHERE h.monitor_id = m.id
         ORDER BY h.time DESC LIMIT 1)
  FROM monitor m
 WHERE m.type = 'push' AND m.active = 1
 ORDER BY m.id
"""


def read(db):
    """Every active push monitor with its last heartbeat. Read only."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)
    try:
        return con.execute(QUERY).fetchall()
    finally:
        con.close()


def parse(t):
    """Kuma stores UTC as 'YYYY-MM-DD HH:MM:SS.mmm'."""
    return dt.datetime.strptime(t.split(".")[0], "%Y-%m-%d %H:%M:%S").replace(
        tzinfo=dt.timezone.utc)


def human(seconds):
    seconds = int(seconds)
    d, rest = divmod(seconds, 86400)
    h, rest = divmod(rest, 3600)
    if d:
        return f"{d} j {h} h"
    if h:
        return f"{h} h {rest // 60:02d}"
    return f"{rest // 60} min"


def overdue(rows, now, grace=GRACE_S, self_name=SELF_NAME):
    """The monitors Kuma should have turned red and did not.

    Returns (late, own): `late` is a list of (id, name, token, age, interval),
    `own` the push token of this job's own monitor (None if it does not exist).
    """
    late, own = [], None
    for mid, name, interval, token, status, time in rows:
        if name == self_name:
            own = token
            continue
        if status is None or time is None:
            continue                      # never pushed: a new monitor
        if int(status) != UP:
            continue                      # down, pending, maintenance: Kuma knows
        age = (now - parse(time)).total_seconds()
        if age > int(interval) + grace:
            late.append((mid, name, token, age, int(interval)))
    return late, own


def push(base, token, status, msg, opener=urllib.request.urlopen):
    q = urllib.parse.urlencode({"status": status, "msg": msg})
    with opener(f"{base}/api/push/{token}?{q}", timeout=20) as r:
        return r.status


def main(now=None, opener=urllib.request.urlopen):
    now = now or dt.datetime.now(dt.timezone.utc)
    rows = read(DB)
    late, own = overdue(rows, now)
    failed = []
    for mid, name, token, age, interval in late:
        msg = (f"aucun passage depuis {human(age)} (attendu aux {human(interval)}) ; "
               "vu par kuma-absence, Kuma n'avait pas sonné")
        print(f"late: #{mid} {name}: {human(age)} for {human(interval)}")
        try:
            push(BASE, token, "down", msg, opener)
        except Exception as e:  # noqa: BLE001 -- one bad push must not hide the others
            print(f"  push failed: {e!r}", file=sys.stderr)
            failed.append(name)
    summary = f"{len(rows)} sondes push lues, {len(late)} en retard"
    if late:
        summary += " : " + ", ".join(n for _, n, *_ in late)[:160]
    print(summary)
    if own is None:
        print(f"no monitor named « {SELF_NAME} »: this run is not reported",
              file=sys.stderr)
        return 1
    if failed:
        push(BASE, own, "down", "poussée impossible pour : " + ", ".join(failed)[:160], opener)
        return 1
    push(BASE, own, "up", summary, opener)
    return 0


if __name__ == "__main__":
    sys.exit(main())
