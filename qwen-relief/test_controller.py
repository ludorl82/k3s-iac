"""python3 -m unittest discover -s qwen-relief -p 'test_*.py'"""

import http.server
import threading
import unittest

import controller
from controller import ABSENT_S, PRESENT_S, READY_S, TICK_S, Decider


def run(timeline, replicas=0, bench_starts_at=None):
    """Plays (seconds, present) stretches; returns [(time, replicas set)]."""
    decider, now, changes = Decider(), 0, []
    for seconds, present in timeline:
        end = now + seconds
        while now < end:
            if bench_starts_at == now:
                replicas = 1
            want = decider.step(now, present, replicas)
            if want is not None:
                replicas = want
                changes.append((now, want))
            now += TICK_S
    return changes


class Decisions(unittest.TestCase):
    def test_nothing_while_qwen4_answers(self):
        self.assertEqual(run([(7200, True)]), [])

    def test_a_restart_of_qwen4_does_not_take_the_card(self):
        self.assertEqual(run([(600, True), (80, False), (600, True)]), [])

    def test_an_outage_starts_it_and_the_return_stops_it(self):
        self.assertEqual(run([(600, True), (3600, False), (3600, True)]),
                         [(600 + ABSENT_S, 1), (4200 + PRESENT_S, 0)])

    def test_a_flapping_qwen4_does_not_make_it_oscillate(self):
        changes = run([(600, True), (300, False)] + [(PRESENT_S - 60, True), (30, False)] * 6)
        self.assertEqual(changes, [(600 + ABSENT_S, 1)])

    def test_started_by_the_bench_it_waits_for_the_pause(self):
        # Started at 600 with qwen4 there for long, qwen4 stopped at 900.
        self.assertEqual(run([(900, True), (3600, False), (3600, True)], bench_starts_at=600),
                         [(4500 + PRESENT_S, 0)])

    def test_started_for_nothing_it_goes_away(self):
        self.assertEqual(run([(3600, True)], bench_starts_at=600), [(600 + PRESENT_S, 0)])

    def test_a_controller_that_restarts_during_an_outage_leaves_it_up(self):
        self.assertEqual(run([(3600, False)], replicas=1), [])


class Report(unittest.TestCase):
    def status(self, silent, ready):
        d = Decider()
        d.step(0, False, 1)
        return d.report(silent, False, 1, ready)[0]

    def test_red_only_without_any_model(self):
        self.assertEqual(self.status(ABSENT_S, False), "up")
        self.assertEqual(self.status(ABSENT_S + READY_S, False), "down")
        self.assertEqual(self.status(ABSENT_S + READY_S, True), "up")
        d = Decider()
        d.step(0, True, 0)
        self.assertEqual(d.report(9999, True, 0, False)[0], "up")


class Presence(unittest.TestCase):
    def ask(self, code):
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.send_response(code)
                self.end_headers()

            def log_message(self, *_):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        controller.QWEN4_URL = f"http://127.0.0.1:{server.server_port}/"
        try:
            return controller.qwen4_present()
        finally:
            server.shutdown()
            server.server_close()

    def test_a_refused_empty_request_is_a_presence(self):
        self.assertTrue(self.ask(400))

    def test_a_loading_server_is_not_there(self):
        self.assertFalse(self.ask(503))

    def test_a_closed_port_is_not_there(self):
        controller.QWEN4_URL = "http://127.0.0.1:1/"
        self.assertFalse(controller.qwen4_present())


if __name__ == "__main__":
    unittest.main()
