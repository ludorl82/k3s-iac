#!/usr/bin/env python3
"""python3 kuma/test_absence.py"""
import datetime as dt
import os
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import absence  # noqa: E402

NOW = dt.datetime(2026, 12, 21, 17, 0, 0, tzinfo=dt.timezone.utc)
DAY, WEEK8 = 93600, 691200


def ago(seconds):
    return (NOW - dt.timedelta(seconds=seconds)).strftime("%Y-%m-%d %H:%M:%S.123")


class Fake:
    """Stands in for urlopen; records every URL."""
    def __init__(self, fail_on=None):
        self.urls, self.fail_on = [], fail_on

    def __call__(self, url, timeout=0):
        self.urls.append(url)
        if self.fail_on and self.fail_on in url:
            raise OSError("refused")
        return self

    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def db(monitors):
    """monitors: (id, name, type, active, interval, token, [(status, age_s)...])"""
    path = tempfile.mkstemp(suffix=".db")[1]
    con = sqlite3.connect(path)
    con.execute("create table monitor (id integer primary key, name text, type text,"
                " active integer, interval integer, push_token text)")
    con.execute("create table heartbeat (id integer primary key autoincrement,"
                " monitor_id integer, status integer, time text)")
    for mid, name, typ, active, interval, token, beats in monitors:
        con.execute("insert into monitor values (?,?,?,?,?,?)",
                    (mid, name, typ, active, interval, token))
        for status, age in beats:
            con.execute("insert into heartbeat (monitor_id, status, time) values (?,?,?)",
                        (mid, status, ago(age)))
    con.commit()
    con.close()
    return path


SELF = (200, absence.SELF_NAME, "push", 1, 7200, "tok-self", [(1, 3600)])


class Overdue(unittest.TestCase):
    def run_on(self, monitors, fail_on=None):
        absence.DB = db(monitors)
        fake = Fake(fail_on)
        rc = absence.main(now=NOW, opener=fake)
        os.unlink(absence.DB)
        return rc, fake.urls

    def test_the_regression_weekly_monitor_past_its_interval(self):
        # L on 2026-12-21: last "up" 8 days and 4 hours ago, Kuma still green
        rc, urls = self.run_on([SELF, (95, "L", "push", 1, WEEK8, "tok-l",
                                       [(1, WEEK8 + 4 * 3600)])])
        self.assertEqual(rc, 0)
        self.assertEqual(len(urls), 2)
        self.assertIn("/api/push/tok-l?status=down", urls[0])
        self.assertIn("8+j+4+h", urls[0])
        self.assertIn("/api/push/tok-self?status=up", urls[1])
        self.assertIn("1+en+retard", urls[1])

    def test_within_interval_and_grace_nothing_is_pushed(self):
        rc, urls = self.run_on([SELF,
                                (57, "A", "push", 1, DAY, "tok-a", [(1, DAY - 60)]),
                                (58, "B", "push", 1, DAY, "tok-b", [(1, DAY + 600)])])
        self.assertEqual(rc, 0)
        self.assertEqual(len(urls), 1)
        self.assertIn("tok-self?status=up", urls[0])
        self.assertIn("0+en+retard", urls[0])

    def test_already_down_is_left_to_kuma(self):
        # the LAST beat decides: an old "up" under a recent "down" is not pushed again
        rc, urls = self.run_on([SELF, (57, "A", "push", 1, DAY, "tok-a",
                                       [(1, 3 * DAY), (0, 2 * DAY)])])
        self.assertEqual([u for u in urls if "tok-a" in u], [])

    def test_pending_and_maintenance_are_left_alone(self):
        rc, urls = self.run_on([SELF,
                                (1, "p", "push", 1, DAY, "tok-p", [(2, 3 * DAY)]),
                                (2, "m", "push", 1, DAY, "tok-m", [(3, 3 * DAY)])])
        self.assertEqual(len(urls), 1)

    def test_paused_other_types_and_never_pushed_are_ignored(self):
        rc, urls = self.run_on([SELF,
                                (45, "paused", "push", 0, 60, "tok-x", [(1, 9 * DAY)]),
                                (8, "site", "http", 1, 60, None, [(1, 9 * DAY)]),
                                (9, "new", "push", 1, 60, "tok-n", [])])
        self.assertEqual(len(urls), 1)
        self.assertIn("2+sondes+push+lues", urls[0])   # itself + "new"

    def test_it_does_not_push_itself_down(self):
        # its own monitor late (first run after a long stop): just reports up
        rc, urls = self.run_on([(200, absence.SELF_NAME, "push", 1, 7200, "tok-self",
                                 [(1, 5 * DAY)])])
        self.assertEqual(rc, 0)
        self.assertEqual(len(urls), 1)
        self.assertIn("tok-self?status=up", urls[0])

    def test_no_own_monitor_is_a_failure_but_the_others_still_ring(self):
        rc, urls = self.run_on([(95, "L", "push", 1, WEEK8, "tok-l", [(1, 2 * WEEK8)])])
        self.assertEqual(rc, 1)
        self.assertEqual(len(urls), 1)
        self.assertIn("tok-l?status=down", urls[0])

    def test_a_failed_push_is_reported_and_does_not_stop_the_rest(self):
        rc, urls = self.run_on([SELF,
                                (1, "one", "push", 1, DAY, "tok-1", [(1, 3 * DAY)]),
                                (2, "two", "push", 1, DAY, "tok-2", [(1, 3 * DAY)])],
                               fail_on="tok-1")
        self.assertEqual(rc, 1)
        self.assertTrue(any("tok-2?status=down" in u for u in urls))
        self.assertIn("tok-self?status=down", urls[-1])

    def test_human(self):
        self.assertEqual(absence.human(691200), "8 j 0 h")
        self.assertEqual(absence.human(93600), "1 j 2 h")
        self.assertEqual(absence.human(4200), "1 h 10")
        self.assertEqual(absence.human(900), "15 min")


if __name__ == "__main__":
    unittest.main()
