"""Tests of the decision models' bench: python3 -m unittest."""
import datetime as dt
import json
import os
import subprocess
import tempfile
import types
import unittest
from unittest import mock

import banc
import decision
import veille_decision as vd

NOW = dt.datetime(2026, 12, 24, 6, 15, tzinfo=dt.timezone.utc)


class Decision(unittest.TestCase):
    def test_every_case_has_an_answer_the_question_allows(self):
        cat = decision.catalogue()
        self.assertEqual(len({m["id"] for m in cat["modeles"]}), len(cat["modeles"]))
        for use in cat["questions"]["usages"]:
            for case in use["cas"]:
                if use["type"] == "choice":
                    self.assertIn(case["attendu"], use["criteria"])
                else:
                    self.assertIsInstance(case["attendu"], bool)
            self.assertEqual(decision.body(use, use["cas"][0])["questions"]["q"]["type"], use["type"])

    def test_reading_an_answer(self):
        self.assertEqual(decision.read({"type": "noul"}, {"noul": 0.2}), (False, 0.8))
        self.assertEqual(decision.read({"type": "choice"}, {"choice": "a", "probabilities": {"a": 0.7, "b": 0.3}}),
                         ("a", 0.7))

    def test_the_summary(self):
        s = decision.summarize([("x", True, 0.9, 0.1), ("x", False, 0.6, 0.3), ("y", True, 1.0, 0.2)])
        self.assertEqual((s["x"]["justes"], s["x"]["cas"], s["x"]["juste"]), (1, 2, 0.5))
        self.assertEqual((s["x"]["confiance_juste"], s["x"]["confiance_faux"]), (0.9, 0.6))
        self.assertEqual((s["tout"]["cas"], s["tout"]["ms_median"], s["y"]["confiance_faux"]), (3, 200, None))

    def run_model(self, model, free, archive_dir=True):
        """A whole run with a fake Hugging Face, server and RAM: (result, what is on the NAS, what is left on the node)."""
        with tempfile.TemporaryDirectory() as root:
            cache, nas = os.path.join(root, "cache"), os.path.join(root, "nas")
            if archive_dir:
                os.makedirs(nas)

            def download(repo, path, size, dest):
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with open(dest, "wb") as f:
                    f.write(b"x" * size)
            server = mock.Mock()
            with mock.patch.object(banc, "CACHE", cache), mock.patch.object(banc, "ARCHIVE", nas), \
                    mock.patch.object(banc, "gguf_files", lambda r, q: [{"path": f"M-{q}.gguf", "size": 1000}]), \
                    mock.patch.object(banc, "download", download), \
                    mock.patch.object(decision, "free_bytes", lambda: free), \
                    mock.patch.object(decision, "serve", lambda path: (server, 1.2)), \
                    mock.patch.object(decision, "ask", lambda uses: {"usages": {"tout": {}}, "ratés": []}), \
                    mock.patch.dict(os.environ, {"DECISION_MODELE": json.dumps(model), "DECISION_MAX_GO": "1"}), \
                    mock.patch("builtins.print") as out:
                code = decision.main()
            r = json.loads(out.call_args[0][0].split(" ", 1)[1])
            on_nas = [f for _, _, names in os.walk(nas) for f in names]
            left = [f for _, _, names in os.walk(cache) for f in names]
            return code, r, on_nas, left, server

    def test_a_kept_model_goes_to_the_nas_and_the_node_keeps_nothing(self):
        code, r, on_nas, left, server = self.run_model({"id": "m", "source": "o/r:Q8_0", "garder": True}, 10**10)
        self.assertEqual((code, r["statut"], r["origine"], r["archives"]), (0, "ok", "hf", ["M-Q8_0.gguf"]))
        self.assertEqual((on_nas, left), (["M-Q8_0.gguf"], []))
        server.kill.assert_called_once()

    def test_a_discovered_model_is_not_kept(self):
        code, r, on_nas, left, _ = self.run_model({"id": "hf-m", "source": "o/r:Q8_0"}, 10**10)
        self.assertEqual((code, r["statut"], on_nas, left), (0, "ok", [], []))

    def test_without_the_nas_it_is_measured_and_cleaned(self):
        code, r, _, left, _ = self.run_model({"id": "m", "source": "o/r:Q8_0", "garder": True}, 10**10, archive_dir=False)
        self.assertEqual((code, r["statut"], left), (0, "ok", []))
        self.assertNotIn("archives", r)

    def test_larger_than_the_free_ram_is_a_result_not_a_load(self):
        code, r, _, left, server = self.run_model({"id": "m", "source": "o/r:Q8_0"}, 10**9)
        self.assertEqual((code, r["statut"], left), (0, "ne_rentre_pas", []))
        server.kill.assert_not_called()

    def test_a_failure_still_cleans_the_node(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "gguf", "o", "r"))
            with open(os.path.join(root, "gguf", "o", "r", "left.gguf"), "wb") as f:
                f.write(b"x" * 50)
            with mock.patch.object(banc, "CACHE", root), \
                    mock.patch.object(banc, "gguf_files", side_effect=OSError("Hugging Face est en panne")), \
                    mock.patch.dict(os.environ, {"DECISION_MODELE": '{"id": "m", "source": "o/r:Q8_0"}'}), \
                    mock.patch("builtins.print") as out:
                self.assertEqual(decision.main(), 1)
            self.assertIn('"statut": "echec"', out.call_args[0][0])
            self.assertFalse(os.path.exists(os.path.join(root, "gguf")))


class Watch(unittest.TestCase):
    def setUp(self):
        self.cat = vd.catalogue()

    def test_once_per_engine_and_per_set_of_questions(self):
        cat, m = self.cat, self.cat["modeles"][0]
        self.assertEqual(len(vd.plan(cat, {}, [], "v1.2.0")), cat["veille"]["par_nuit"])
        done = {"mesures": {vd.key(x, "v1.2.0", cat): {} for x in cat["modeles"]}}
        self.assertEqual(vd.plan(cat, done, [], "v1.2.0"), [])
        self.assertEqual(vd.plan(cat, done, [{"id": "hf-x", "source": "o/x:Q8_0"}], "v1.2.0")[0]["id"], "hf-x")
        self.assertEqual(vd.plan(cat, done, [], "v1.3.0")[0], m)
        newer = dict(cat, questions=dict(cat["questions"], version=cat["questions"]["version"] + 1))
        self.assertEqual(vd.plan(newer, done, [], "v1.2.0")[0], m)

    def test_the_job(self):
        m = self.cat["modeles"][0]
        job = vd.manifest(m, "v1.2.0", self.cat, NOW, nas=True)
        spec = job["spec"]["template"]["spec"]
        self.assertEqual(spec["nodeSelector"], {"kubernetes.io/hostname": "luna"})
        self.assertEqual(spec["containers"][0]["image"], "ghcr.io/ggml-org/llama.cpp:full-v1.2.0")
        self.assertEqual([v["name"] for v in spec["volumes"]], ["cache", "scripts", "archive"])
        self.assertNotIn("archive", [v["name"] for v in vd.manifest(m, "v1.2.0", self.cat, NOW)["spec"]["template"]["spec"]["volumes"]])
        self.assertRegex(job["metadata"]["name"], r"^decision-1224-[0-9a-f]{8}$")

    def test_discovery(self):
        fresh = (NOW - dt.timedelta(days=2)).isoformat()
        repos = [{"id": f"ggml-org/{n}", "createdAt": created, "downloads": 9000, "tags": tags}
                 for n, created, tags in (("New-D-GGUF", fresh, ["gguf", "decision-model"]),
                                          ("tiny-d-for-testing-GGUF", fresh, ["gguf"]),
                                          ("Kev-4B-GGUF", fresh, ["gguf"]), ("Old-GGUF", "2026-01-01T00:00:00Z", ["gguf"]),
                                          ("NoGguf", fresh, ["safetensors"]), ("Huge-GGUF", fresh, ["gguf"]))]
        get = lambda url: repos if "author=ggml-org" in url else []
        files = lambda repo, quant: [{"size": 90e9 if "Huge" in repo or quant == "Q4_K_M" else 5e9}]
        found = vd.discoveries(dict(self.cat, decouverte=dict(self.cat["decouverte"], par_nuit=5)), {}, get, NOW, files)
        self.assertEqual([(m["id"], m["source"]) for m in found], [("hf-new-d", "ggml-org/New-D-GGUF:Q8_0")])
        self.assertEqual(vd.discoveries(self.cat, {"decouverts": {"ggml-org/New-D-GGUF": "x"}}, get, NOW, files), [])

    def test_preparing_the_node(self):
        answer = lambda code, out: (lambda *a, **k: types.SimpleNamespace(returncode=code, stdout=out, stderr=""))
        log = lambda m: None
        self.assertEqual(vd.prepare("u@luna", log, answer(0, "déplacement de robin\ndeplaces: robin\ndomaines: worker4 \nmemoire_libre_kib: 9\n")),
                         (["worker4"], ["robin"]))
        self.assertEqual(vd.prepare("u@luna", log, answer(0, "domaines: \n")), ([], []))
        with self.assertRaises(vd.Busy):
            vd.prepare("u@luna", log, answer(3, "une arcade roule encore"))
        with self.assertRaises(RuntimeError):
            vd.prepare("u@luna", log, answer(255, ""))

    def test_bringing_the_guests_back(self):
        calls = []
        def host(codes):
            def run(cmd, **k):
                calls.append((cmd[-3], cmd[-1]))
                return types.SimpleNamespace(returncode=codes[(cmd[-3], cmd[-1])], stdout="", stderr="")
            return run
        log, peers = (lambda m: None), ["u@stella", "u@vega"]
        # robin is on vega, worker4 on stella: each is asked where it is.
        codes = {("u@stella", "robin"): 4, ("u@vega", "robin"): 0, ("u@stella", "worker4"): 0}
        self.assertEqual(vd.bring_back(["robin", "worker4"], peers, log, host(codes)), [])
        self.assertEqual(calls, [("u@stella", "robin"), ("u@vega", "robin"), ("u@stella", "worker4")])
        # A move that fails, a guest found nowhere, hosts that do not answer: not back.
        self.assertEqual(vd.bring_back(["robin"], peers, log, host({("u@stella", "robin"): 1})), ["robin"])
        self.assertEqual(vd.bring_back(["robin"], peers, log, host({("u@stella", "robin"): 4, ("u@vega", "robin"): 4})), ["robin"])
        def down(cmd, **k):
            raise subprocess.TimeoutExpired(cmd, 1)
        self.assertEqual(vd.bring_back(["robin"], peers, log, down), ["robin"])

    def run_watch(self, **over):
        calls = []
        v = types.SimpleNamespace(
            NOW=NOW, PLAN_ONLY=False, log=lambda m: None, get_json=lambda url: [], image_exists=lambda i: True,
            nas_answers=lambda: True, notify=lambda *a: calls.append("notify"),
            s3_read=lambda k, d: {"moteurs": {"llamacpp": {"version": "v1.2.0"}}} if k == "etat.json" else over.get(k, d),
            s3_write=lambda k, o: calls.append(k),
            run_job_raw=lambda job, marker: (calls.append("job"), {"modele": "m", "statut": "ok",
                                             "usages": {"tout": {"justes": 5, "cas": 6, "ms_median": 900}}})[1])
        if "job" in over:
            v.run_job_raw = over["job"]
        back = lambda moved, peers, log: (calls.append(("back", moved, peers)), over.get("left", []))[1]
        with mock.patch.object(vd, "prepare", over.get("prepare", lambda t, log: (calls.append("prepare"), ([], ["robin"]))[1])), \
                mock.patch.object(vd, "bring_back", back):
            try:
                return vd.run(v), calls
            except RuntimeError as e:
                return e, calls

    def test_nothing_new_does_not_touch_the_node(self):
        done = {"mesures": {vd.key(m, "v1.2.0", self.cat): {} for m in self.cat["modeles"]}}
        self.assertEqual(self.run_watch(**{"decision-etat.json": done}), ([], []))

    def test_a_run_prepares_once_then_measures(self):
        results, calls = self.run_watch()
        self.assertEqual(calls[0], "prepare")
        self.assertEqual((calls.count("prepare"), calls.count("job"), calls[-1]), (1, self.cat["veille"]["par_nuit"], "notify"))
        self.assertIn(("back", ["robin"], ["ludorl82@stella.tptpt.in", "ludorl82@vega.tptpt.in"]), calls)
        self.assertEqual(vd.failed(results), [])

    def test_the_guests_come_back_even_when_a_job_blows_up(self):
        def boom(job, marker):
            raise RuntimeError("the API server is away")
        error, calls = self.run_watch(job=boom)
        self.assertIsInstance(error, RuntimeError)
        self.assertEqual([c[0] for c in calls if isinstance(c, tuple)], ["back"])

    def test_a_guest_that_does_not_come_back_is_red(self):
        results, _ = self.run_watch(left=["robin"])
        self.assertEqual(vd.failed(results), ["luna"])
        self.assertIn("robin", results[-1]["erreur"])
        self.assertEqual(vd.line(results[0]), "m : 5 justes sur 6, 0,9 s par décision")

    def test_an_arcade_that_will_not_stop_is_red_and_nothing_runs(self):
        def busy(target, log):
            raise vd.Busy("une arcade ne s'est pas arrêtée")
        results, calls = self.run_watch(prepare=busy)
        self.assertEqual((calls, vd.failed(results)), ([], ["luna"]))

    def test_the_line_keeps_the_dot_of_a_model_name(self):
        r = {"modele": "kev-0.8b", "statut": "ok", "usages": {"tout": {"justes": 35, "cas": 53, "ms_median": 253}}}
        self.assertEqual(vd.line(r), "kev-0.8b : 35 justes sur 53, 0,3 s par décision")

    def test_what_is_red(self):
        self.assertEqual(vd.failed([{"modele": "a", "statut": "echec"}, {"modele": "b", "statut": "echec", "decouvert": True},
                                    {"modele": "c", "statut": "ne_rentre_pas"},
                                    {"modele": "d", "statut": "ok", "archive_erreur": "plein"}]), ["a", "d"])


if __name__ == "__main__":
    unittest.main()
