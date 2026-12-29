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


class Card(unittest.TestCase):
    def run_card(self, used, own=3000, layers=(33, 33), size=3 * 10**9, serve=None):
        """A card Job with a fake card of 6144 MiB: (code, result, files left, server, what serve was given)."""
        with tempfile.TemporaryDirectory() as root:
            server, served = mock.Mock(), []
            readings = iter([("RTX", used, 6144), ("RTX", used + own, 6144)])

            def download(repo, path, size, dest):
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                open(dest, "wb").close()

            def fake_serve(path, on_card=False):
                served.append(on_card)
                return server, 2.0
            sampler = mock.Mock(peak={"0": used + own + 100})
            with mock.patch.object(banc, "CACHE", root), mock.patch.object(banc, "ARCHIVE", os.path.join(root, "nas")), \
                    mock.patch.object(banc, "gguf_files", lambda r, q: [{"path": "M.gguf", "size": size}]), \
                    mock.patch.object(banc, "download", download), mock.patch.object(banc, "Sampler", lambda: sampler), \
                    mock.patch.object(decision, "card", lambda: next(readings)), \
                    mock.patch.object(decision, "offloaded", lambda: list(layers) if layers else None), \
                    mock.patch.object(decision, "serve", serve or fake_serve), \
                    mock.patch.object(decision, "ask", lambda uses: {"usages": {"tout": {}}, "ratés": []}), \
                    mock.patch.dict(os.environ, {"DECISION_MODELE": '{"id": "m", "source": "o/r:Q8_0", "garder": true}',
                                                 "DECISION_CARTE": "1"}), \
                    mock.patch("builtins.print") as out:
                code = decision.main()
            r = json.loads(out.call_args[0][0].split(" ", 1)[1])
            return code, r, [f for _, _, names in os.walk(root) for f in names], server, served

    def test_a_model_that_fits_beside_the_tenants_is_measured_on_the_card(self):
        code, r, left, server, served = self.run_card(used=1657)
        self.assertEqual((code, r["statut"], r["mode"], served, left), (0, "ok", "carte", [True], []))
        self.assertEqual((r["carte"], r["vram_voisins_mio"], r["vram_modele_mio"], r["vram_pic_mio"], r["couches"]),
                         ("RTX", 1657, 3000, 3100, [33, 33]))
        self.assertNotIn("archives", r)                       # the CPU's Job is the one that keeps a model
        server.kill.assert_called_once()

    def test_what_the_tenants_leave_decides_and_nothing_is_fetched_or_loaded(self):
        # 6144 - 1657 MiB = 4.70 GB free; the files, 0.7 of margin and 0.5 of reserve must fit in it.
        for size, fits in ((3.4e9, True), (3.6e9, False), (5.77e9, False)):
            fetched = []
            with mock.patch.object(decision, "fetch", lambda r, q: (fetched.append(r), ("/x", size, "hf"))[1]):
                code, r, _, server, served = self.run_card(used=1657, own=int(size / 2**20), size=int(size))
            self.assertEqual((code, r["statut"] == "ok", bool(fetched), bool(served)), (0, fits, fits, fits), size)
            self.assertEqual(r["statut"], "ok" if fits else "ne_rentre_pas")
        # A tenant that took more room since: the same model no longer fits.
        self.assertEqual(self.run_card(used=3000, size=int(3.4e9))[1]["statut"], "ne_rentre_pas")

    def test_a_time_measured_off_the_card_is_not_called_the_cards(self):
        for own, layers in ((200, None), (3000, (20, 33))):   # the memory did not move; the log counts a partial offload
            code, r, _, server, _ = self.run_card(used=1657, own=own, layers=layers)
            self.assertEqual((code, r["statut"]), (0, "pas_sur_la_carte"))
            self.assertNotIn("usages", r)
            server.kill.assert_called_once()

    def test_a_server_that_dies_on_the_card_is_a_failure_and_the_node_is_cleaned(self):
        def dead(path, on_card=False):
            raise RuntimeError("le serveur est mort au chargement")
        code, r, left, _, _ = self.run_card(used=1657, serve=dead)
        self.assertEqual((code, r["statut"], r["mode"], left), (1, "echec", "carte", []))

    def test_a_card_that_refuses_the_memory_is_a_model_that_does_not_fit(self):
        def dead(path, on_card=False):
            raise RuntimeError("le serveur est mort au chargement")
        said = ["0.01 E llama_init_from_model: failed to initialize the context: failed to allocate compute pp buffers"]
        with mock.patch.object(decision, "tail", lambda path: said):
            code, r, left, _, _ = self.run_card(used=1657, serve=dead)
        self.assertEqual((code, r["statut"], r["serveur"], left), (0, "ne_rentre_pas", said, []))

    def test_the_servers_command(self):
        with mock.patch.object(subprocess, "Popen", side_effect=RuntimeError("stop")) as popen, \
                mock.patch.object(decision, "LOG", os.devnull):
            for on_card in (False, True):
                with self.assertRaises(RuntimeError):
                    decision.serve("/m.gguf", on_card)
        cpu, card = (c[0][0] for c in popen.call_args_list)
        self.assertNotIn("-ngl", cpu)
        self.assertEqual(card[card.index("-ngl") + 1], "999")

    def test_reading_the_card_and_the_log(self):
        smi = types.SimpleNamespace(stdout="NVIDIA GeForce RTX 3060 Laptop GPU, 1657, 6144\n")
        with mock.patch.object(subprocess, "run", return_value=smi):
            self.assertEqual(decision.card(), ("NVIDIA GeForce RTX 3060 Laptop GPU", 1657, 6144))
        with tempfile.NamedTemporaryFile("w", suffix=".log") as f:
            f.write("load_tensors: offloaded 33/33 layers to GPU\n")
            f.flush()
            self.assertEqual(decision.offloaded(f.name), [33, 33])
        self.assertIsNone(decision.offloaded(os.devnull))
        self.assertIsNone(decision.offloaded("/nowhere.log"))

    def test_both_jobs_leave_nothing_on_their_node(self):
        for card in ("", "1"):                                # the CPU's on luna, the card's on a speech node
            with tempfile.TemporaryDirectory() as root:
                os.makedirs(os.path.join(root, "gguf"))
                open(os.path.join(root, "gguf", "M.gguf"), "wb").close()
                env = {"DECISION_MODELE": '{"id": "m", "source": "o/r:Q8_0"}', "DECISION_CARTE": card}
                done = lambda m, u: {"modele": "m", "statut": "ok"}
                with mock.patch.object(banc, "CACHE", root), mock.patch.dict(os.environ, env), mock.patch("builtins.print"), \
                        mock.patch.object(decision, "measure", done), mock.patch.object(decision, "measure_card", done):
                    decision.main()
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
        # Not vega: Frigate and bge-m3 live there and would weigh on the times.
        self.assertEqual(spec["nodeSelector"], {"kubernetes.io/hostname": "stella"})
        self.assertNotIn(self.cat["veille"]["ssh"], self.cat["veille"]["retour"])
        self.assertEqual(spec["containers"][0]["image"], "ghcr.io/ggml-org/llama.cpp:full-v1.2.0")
        self.assertEqual([v["name"] for v in spec["volumes"]], ["cache", "scripts", "archive"])
        self.assertNotIn("archive", [v["name"] for v in vd.manifest(m, "v1.2.0", self.cat, NOW)["spec"]["template"]["spec"]["volumes"]])
        self.assertRegex(job["metadata"]["name"], r"^decision-1224-[0-9a-f]{8}$")
        self.assertNotIn("runtimeClassName", spec)
        self.assertIn("kubernetes.io/ingress-bandwidth", job["spec"]["template"]["metadata"]["annotations"])

    def test_the_cards_job(self):
        m = self.cat["modeles"][0]
        cpu = vd.manifest(m, "v1.2.0", self.cat, NOW, nas=True)
        for node in ("arcade1", "arcade2"):
            job = vd.manifest(m, "v1.2.0", self.cat, NOW, nas=True, card=node)
            spec, c = job["spec"]["template"]["spec"], job["spec"]["template"]["spec"]["containers"][0]
            env = {e["name"]: e["value"] for e in c["env"]}
            self.assertEqual((spec["nodeSelector"], spec["runtimeClassName"]), ({"kubernetes.io/hostname": node}, "nvidia-cdi"))
            self.assertEqual(c["image"], "ghcr.io/ggml-org/llama.cpp:full-cuda-v1.2.0")
            # The card is the model's alone: nothing is kept for a tenant.
            self.assertEqual((env["DECISION_CARTE"], env["NVIDIA_VISIBLE_DEVICES"], env["DECISION_CARTE_MARGE_GO"],
                              env["DECISION_CARTE_RESERVE_GO"]), ("1", "all", "0.7", "0"))
            self.assertNotIn("nvidia.com/gpu", json.dumps(job))
            # The arcades are reserved: tolerated. Game mode: never.
            self.assertEqual([t["key"] for t in spec["tolerations"]], ["dedicated"])
            self.assertEqual(job["spec"]["activeDeadlineSeconds"], 1200)
            self.assertNotEqual(job["metadata"]["name"], cpu["metadata"]["name"])
            # It fetches the files itself: the NAS is mounted there too.
            self.assertIn("archive", [v["name"] for v in spec["volumes"]])
        for elsewhere in ("stella", "vega", "luna"):          # vega's card is Frigate's and bge-m3's
            with self.assertRaises(ValueError):
                vd.manifest(m, "v1.2.0", self.cat, NOW, card=elsewhere)

    def test_the_cards_are_the_speech_nodes(self):
        speech = vd.veille_voix.catalogue()["veille"]
        nodes = self.cat["veille"]["carte"]["noeuds"]
        self.assertEqual(nodes, ["arcade1", "arcade2"])
        self.assertLessEqual(set(nodes), set(speech["noeuds_permis"]))
        # What the speech bench pauses is the house's speech, wherever it runs.
        self.assertEqual({t["deployment"] for t in speech["pause"] if "si_pod" not in t}, {"stt", "voix"})
        self.assertNotIn(self.cat["veille"]["noeud"], nodes)
        # The nodes that held these cards before: their measurements stand.
        self.assertEqual(self.cat["veille"]["carte"]["noeuds_avant"], ["stella", "vega"])

    def test_what_the_card_is_owed(self):
        cat, (a, b, c) = self.cat, self.cat["modeles"][:3]
        state = {"mesures": {vd.key(a, "v1.2.0", cat): {"statut": "ok"},
                             vd.key(b, "v1.2.0", cat): {"statut": "ok", "carte": "ne_rentre_pas", "carte_noeud": "vega"},
                             vd.key(c, "v1.2.0", cat): {"statut": "ok", "carte": "ok"},      # on luna's card, before
                             vd.key({"id": "hf-y", "source": "o/y:Q8_0"}, "v1.2.0", cat):
                                 {"statut": "ok", "carte": "ok", "carte_noeud": "arcade2"},
                             vd.key({"id": "hf-x", "source": "o/x:Q8_0"}, "v1.2.0", cat): {"statut": "ok"},
                             vd.key({"id": "big", "source": "o/big:Q8_0"}, "v1.2.0", cat): {"statut": "ne_rentre_pas"},
                             vd.key(a, "v1.1.0", cat): {"statut": "ok"}}}
        self.assertEqual(vd.card_owed(cat, state, "v1.2.0"),
                         [{"id": a["id"], "source": a["source"]}, {"id": c["id"], "source": c["source"]},
                          {"id": "hf-x", "source": "o/x:Q8_0"}])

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
        """One run, the cluster and the bucket played. calls: « prepare », « job » (CPU), (« carte », node),
        (« back », …), (service, replicas) for a scale, « notify »."""
        calls, notes = [], []
        self.notes, self.written = notes, {}
        cuda = over.get("cuda", True)
        files = {"etat.json": {"moteurs": {"llamacpp": {"version": "v1.2.0"}}},
                 **{k: v for k, v in over.items() if k.endswith(".json")}}
        services = {name: {"spec": {"replicas": 1}, "status": {"replicas": 1}} for name in ("voix/stt", "voix/voix")}
        self.services = services

        def k8s(method, path, body=None):
            if path.startswith("/api/v1/nodes/"):             # game mode: the taint of an arcade
                playing = path.rsplit("/", 1)[1] in over.get("playing", ())
                return {"spec": {"taints": [{"key": "jeu", "value": "actif", "effect": "NoExecute"}] if playing else []}}
            namespace, _, name, _ = path.rsplit("/", 4)[1:]
            service = services[f"{namespace}/{name}"]         # KeyError: a Deployment the watch may not touch
            if method == "PUT":
                service["spec"]["replicas"] = service["status"]["replicas"] = body["spec"]["replicas"]
                calls.append((f"{namespace}/{name}", body["spec"]["replicas"]))
            return json.loads(json.dumps(service))

        def write(k, o):
            files[k] = self.written[k] = json.loads(json.dumps(o))
            if k != "cartes-voix.json":
                calls.append(k)

        def job(manifest, marker):
            mode = manifest["metadata"]["labels"]["banc/mode"]
            card = mode != "decision"
            node = manifest["spec"]["template"]["spec"]["nodeSelector"]["kubernetes.io/hostname"]
            calls.append(({"decision-carte": "carte", "decision-jour": "jour"}[mode], node) if card else "job")
            if card:                                          # the cards are the bench's while it measures
                assert [s["spec"]["replicas"] for s in services.values()] == [0, 0]
                assert files["cartes-voix.json"]["banc"] == "decision"
            r = (over["job"] if "job" in over else lambda *a: {"statut": "ok", "usages": {
                "tout": {"justes": 5, "cas": 6, "ms_median": 900}}})(manifest, marker)
            env = {e["name"]: e["value"] for e in manifest["spec"]["template"]["spec"]["containers"][0]["env"]}
            return r and dict(r, modele=json.loads(env["DECISION_MODELE"])["id"])     # the Job names its model

        v = types.SimpleNamespace(
            NOW=NOW, PLAN_ONLY=over.get("plan_only", False), log=lambda m: None, get_json=lambda url: [],
            image_exists=lambda i: cuda or "cuda" not in i, k8s=k8s, run_job_raw=job,
            nas_answers=lambda: True, notify=lambda *a: (calls.append("notify"), notes.append(a))[0],
            s3_read=lambda k, d: json.loads(json.dumps(files.get(k, d))), s3_write=write)
        back = lambda moved, peers, log: (calls.append(("back", moved, peers)), over.get("left", []))[1]
        fetch = over.get("fetch", lambda v, cat: None)            # the console has no set, unless a test says so
        with mock.patch.object(vd, "prepare", over.get("prepare", lambda t, log: (calls.append("prepare"), ([], ["robin"]))[1])), \
                mock.patch.object(vd, "bring_back", back), mock.patch.object(vd.time, "sleep", lambda s: None), \
                mock.patch.object(vd, "fetch_daily", fetch):
            try:
                return vd.run(v), calls
            except RuntimeError as e:
                return e, calls

    def cards(self, calls, what="carte"):
        return [c[1] for c in calls if isinstance(c, tuple) and c[0] == what]

    DAY = {"source": "essai", "cas": [{"usage": "verdict", "etat": f"Phrase : a{i}.\nCode :\na = {i}", "attendu": i % 2 == 0}
                                      for i in range(6)] + [{"usage": "aiguillage", "etat": "Monte le son", "attendu": "media"}]}

    def all_measured(self, **more):
        """Every model of the catalogue measured on the fixed cases, CPU and card."""
        return {"mesures": {vd.key(m, "v1.2.0", self.cat): {"statut": "ok", "carte": "ok", "carte_noeud": "stella"}
                            for m in self.cat["modeles"]}, **more}

    def test_the_cases_of_the_day_are_checked_one_by_one(self):
        raw = {"cas": self.DAY["cas"] + [
            {"usage": "inconnu", "etat": "x", "attendu": True}, {"usage": "verdict", "etat": "x", "attendu": "oui"},
            {"usage": "aiguillage", "etat": "x", "attendu": "cuisine"}, {"usage": "verdict", "etat": "", "attendu": True},
            {"usage": "verdict", "etat": "x" * 1501, "attendu": True}, {"usage": "verdict", "attendu": True}, "x"]}
        uses, dropped = vd.daily_cases(self.cat, raw)
        self.assertEqual(([u["id"] for u in uses], [len(u["cas"]) for u in uses], dropped), (["aiguillage", "verdict"], [1, 6], 7))
        # The question and its criteria are the catalogue's; only the cases are the day's.
        mine = next(u for u in self.cat["questions"]["usages"] if u["id"] == "aiguillage")
        self.assertEqual((uses[0]["instructions"], uses[0]["criteria"], uses[0]["cas"]),
                         (mine["instructions"], mine["criteria"], [{"etat": "Monte le son", "attendu": "media"}]))
        many = {"cas": [{"usage": "verdict", "etat": str(i), "attendu": True} for i in range(100)]}
        uses, dropped = vd.daily_cases(self.cat, many)
        self.assertEqual((len(uses[0]["cas"]), dropped), (self.cat["veille"]["jour"]["max_cas"], 40))
        for junk in ({}, [], {"cas": "x"}, None):
            self.assertEqual(vd.daily_cases(self.cat, junk), ([], 0))

    def test_the_newest_set_not_too_old_is_the_one_asked(self):
        def at(**files):
            return vd.daily_set(types.SimpleNamespace(NOW=NOW, log=lambda m: None, s3_read=lambda k, d: files.get(k, d)), self.cat, {})
        self.assertIsNone(at())
        self.assertEqual(at(**{"decision-jour/2026-12-23.json": self.DAY, "decision-jour/2026-12-22.json": {}})["date"], "2026-12-23")
        day = at(**{"decision-jour/2026-12-24.json": self.DAY})
        self.assertEqual((day["date"], day["source"], day["cas"]), ("2026-12-24", "essai", 7))
        self.assertIsNone(at(**{"decision-jour/2026-12-21.json": self.DAY}))                 # three days old
        self.assertIsNone(at(**{"decision-jour/2026-12-24.json": {"cas": self.DAY["cas"][:4]}}))   # too few to say anything

    def test_the_job_of_the_day_carries_its_cases(self):
        m, day = self.cat["modeles"][0], {"date": "2026-12-24", "usages": vd.daily_cases(self.cat, self.DAY)[0]}
        job = vd.manifest(m, "v1.2.0", self.cat, NOW, card="arcade2", day=day)
        env = {e["name"]: e["value"] for e in job["spec"]["template"]["spec"]["containers"][0]["env"]}
        self.assertEqual(json.loads(env["DECISION_JOUR"]), day["usages"])
        self.assertEqual((env["DECISION_CARTE"], job["metadata"]["labels"]["banc/mode"], job["spec"]["activeDeadlineSeconds"]),
                         ("1", "decision-jour", 900))
        self.assertNotEqual(job["metadata"]["name"], vd.manifest(m, "v1.2.0", self.cat, NOW, card="arcade2")["metadata"]["name"])
        with self.assertRaises(ValueError):
            vd.manifest(m, "v1.2.0", self.cat, NOW, day=day)
        # In the Job, those cases are the ones asked.
        asked = []
        with mock.patch.dict(os.environ, {"DECISION_MODELE": json.dumps(m), "DECISION_CARTE": "1", "DECISION_JOUR": env["DECISION_JOUR"]}), \
                mock.patch.object(decision, "measure_card", lambda model, uses: (asked.append(uses), {"modele": "m", "statut": "ok"})[1]), \
                mock.patch.object(decision, "sweep", lambda root: 0), mock.patch("builtins.print"):
            decision.main()
        self.assertEqual(asked, [day["usages"]])

    def test_the_set_of_the_day_is_asked_once_of_every_model_the_cards_measured_and_kept_apart(self):
        state = self.all_measured()
        gone = vd.key(self.cat["modeles"][-1], "v1.2.0", self.cat)
        state["mesures"][gone]["carte"] = "ne_rentre_pas"                                    # not asked every night
        results, calls = self.run_watch(**{"decision-etat.json": state, "decision-jour/2026-12-24.json": self.DAY})
        n = len(self.cat["modeles"]) - 1
        self.assertEqual((calls.count("prepare"), calls.count("job"), self.cards(calls), len(self.cards(calls, "jour"))), (0, 0, [], n))
        self.assertEqual(set(self.cards(calls, "jour")), {"arcade1", "arcade2"})
        self.assertEqual([c for c in calls if isinstance(c, tuple) and c[0].startswith("voix/")],
                         [("voix/stt", 0), ("voix/voix", 0), ("voix/stt", 1), ("voix/voix", 1)])
        rows = self.written["decision-jour-index.json"]
        self.assertEqual([(r["modele"], r["jour"], r["jeu"], r["statut"]) for r in rows],
                         [(m["id"], "2026-12-24", "essai", "ok") for m in self.cat["modeles"][:n]])
        self.assertNotIn("decision-index.json", self.written)                                # the fixed cases' index is not touched
        after = self.written["decision-etat.json"]
        self.assertEqual((after["mesures"], set(after["jour"]["2026-12-24"])), (state["mesures"], {m["id"] for m in self.cat["modeles"][:n]}))
        self.assertEqual((len(self.notes), self.notes[0][0]), (1, "Banc de décision, jeu du 2026-12-24 : 7 cas"))
        self.assertIn(f"{self.cat['modeles'][0]['id']} : 5 justes sur 6, 900 ms", self.notes[0][1])
        self.assertEqual(vd.failed(results), [])
        # The night after, the same set: nobody is asked again, nothing is paused.
        again = {"decision-etat.json": after, "decision-jour/2026-12-24.json": self.DAY}
        self.assertEqual(self.run_watch(**again), ([], []))
        # A run that died half-way asks only the rest.
        del after["jour"]["2026-12-24"][self.cat["modeles"][0]["id"]]
        _, calls = self.run_watch(**again)
        self.assertEqual(len(self.cards(calls, "jour")), 1)

    def test_a_job_of_the_day_that_fails_is_red_and_the_plan_asks_nothing(self):
        files = {"decision-etat.json": self.all_measured(), "decision-jour/2026-12-24.json": self.DAY}
        results, _ = self.run_watch(job=lambda job, marker: None, **files)
        self.assertEqual(vd.failed(results), [m["id"] for m in self.cat["modeles"]])
        self.assertEqual(self.run_watch(plan_only=True, **files), ([], []))

    def console(self, stdout, code=0, files=None):
        """fetch_daily against a played console and bucket: (the day or the error, what was written, the ssh command)."""
        written, seen = {}, []
        def run(cmd, **k):
            seen.append(cmd)
            return types.SimpleNamespace(returncode=code, stdout=stdout, stderr="")
        v = types.SimpleNamespace(NOW=NOW, log=lambda m: None, s3_read=lambda k, d: (files or {}).get(k, d),
                                  s3_write=lambda k, o: written.__setitem__(k, o))
        try:
            return vd.fetch_daily(v, self.cat, run), written, seen[0]
        except (RuntimeError, ValueError) as e:
            return e, written, seen[0]

    def test_the_set_of_the_day_is_fetched_from_the_console_into_the_bucket(self):
        line = "DECISION-JOUR " + json.dumps({**self.DAY, "date": "2026-12-23", "source": "verdicts de la nuit (session A)"})
        day, written, cmd = self.console("motd\n" + line + "\n")
        self.assertEqual((day, list(written)), ("2026-12-23", ["decision-jour/2026-12-23.json"]))
        self.assertEqual(written["decision-jour/2026-12-23.json"], {"source": "verdicts de la nuit (session A)", "cas": self.DAY["cas"]})
        # The console container's sshd, its pinned key, and no command of ours: the key is forced.
        self.assertEqual((cmd[cmd.index("-p") + 1], cmd[-1]), ("2222", "ludorl82@coquille.tptpt.in"))
        self.assertIn("StrictHostKeyChecking=yes", cmd)
        hosts = open(os.path.join(os.path.dirname(os.path.abspath(vd.__file__)), "known-hosts.yaml"), encoding="utf-8").read()
        self.assertIn("    [coquille.tptpt.in]:2222 ssh-ed25519 ", hosts)
        # That day's file is already there (asked once; one put by hand wins): not written again.
        self.assertEqual(self.console(line, files={"decision-jour/2026-12-23.json": {"cas": []}})[:2], ("2026-12-23", {}))
        # A night without verdicts is a quiet day, not a failure.
        self.assertEqual(self.console('DECISION-JOUR {"date": null, "source": "x", "cas": []}')[:2], (None, {}))
        # Anything else is: a console that refuses, no line, two lines, junk, a day that is not a day.
        for out, code in ((line, 255), ("", 0), (line + "\n" + line, 0), ("DECISION-JOUR [1]", 0), ("DECISION-JOUR {oops", 0),
                          ('DECISION-JOUR {"date": "../../etat", "cas": [{}]}', 0)):
            error, written, _ = self.console(out, code)
            self.assertIsInstance(error, (RuntimeError, ValueError), out)
            self.assertEqual(written, {})

    def test_a_console_that_cannot_be_asked_is_red_and_the_bench_goes_on(self):
        def down(v, cat):
            raise RuntimeError("ssh ludorl82@coquille.tptpt.in : code 255")
        results, calls = self.run_watch(fetch=down, **{"decision-etat.json": self.all_measured()})
        self.assertEqual((calls, vd.failed(results)), ([], ["jeu du jour"]))                # nothing else to do: only that
        results, calls = self.run_watch(fetch=down)
        n = self.cat["veille"]["par_nuit"]
        self.assertEqual((calls.count("job"), len(self.cards(calls)), vd.failed(results)), (n, n, ["jeu du jour"]))
        self.assertIn(f"{n} modèles", self.notes[0][0])
        # The plan asks nobody.
        self.assertEqual(self.run_watch(fetch=down, plan_only=True), ([], []))

    def test_what_the_console_gave_is_asked_the_same_night(self):
        def fetch(v, cat):
            v.s3_write("decision-jour/2026-12-23.json", self.DAY)
        _, calls = self.run_watch(fetch=fetch, **{"decision-etat.json": self.all_measured()})
        self.assertEqual(len(self.cards(calls, "jour")), len(self.cat["modeles"]))
        self.assertEqual(self.written["decision-jour-index.json"][0]["jour"], "2026-12-23")

    def test_the_state_forgets_old_days(self):
        days = {f"2026-11-{d:02d}": {"x": "ok"} for d in range(1, 31)}
        _, _ = self.run_watch(**{"decision-etat.json": self.all_measured(jour=days), "decision-jour/2026-12-24.json": self.DAY})
        kept = self.written["decision-etat.json"]["jour"]
        self.assertEqual((len(kept), min(kept), max(kept)), (30, "2026-11-02", "2026-12-24"))

    def test_nothing_new_does_not_touch_the_node(self):
        done = {"mesures": {vd.key(m, "v1.2.0", self.cat): {"statut": "ok", "carte": "ok", "carte_noeud": "stella"}
                            for m in self.cat["modeles"]}}
        self.assertEqual(self.run_watch(**{"decision-etat.json": done}), ([], []))

    def test_a_run_measures_the_cpu_on_stella_then_the_cards_of_the_arcades(self):
        results, calls = self.run_watch()
        self.assertEqual(calls[0], "prepare")
        n = self.cat["veille"]["par_nuit"]
        self.assertEqual((calls.count("prepare"), calls.count("job"), len(self.cards(calls)), calls[-1]), (1, n, n, "notify"))
        # The guests are back on stella before the speech models are paused, and
        # those are back before anybody is told.
        order = [c for c in calls if c in ("job", "notify") or isinstance(c, tuple) and c[0] != "carte" or c[:1] == ("carte",)]
        order = ["carte" if c[:1] == ("carte",) else c[0] if isinstance(c, tuple) else c for c in order]
        self.assertEqual(order, ["job"] * n + ["back", "voix/stt", "voix/voix"] + ["carte"] * n + ["voix/stt", "voix/voix", "notify"])
        self.assertEqual([c for c in calls if isinstance(c, tuple) and c[0].startswith("voix/")],
                         [("voix/stt", 0), ("voix/voix", 0), ("voix/stt", 1), ("voix/voix", 1)])
        # One model per node at a time: both cards work.
        self.assertEqual(set(self.cards(calls)), {"arcade1", "arcade2"})
        state = self.written["decision-etat.json"]
        self.assertTrue(all(m["carte"] == "ok" and m["carte_noeud"] in ("arcade1", "arcade2") for m in state["mesures"].values()))
        self.assertNotIn("pause", state)
        self.assertEqual(self.written["cartes-voix.json"], {})
        row = self.written["decision-index.json"][0]
        self.assertEqual((row["noeud"], row["carte"]["usages"]["tout"]["ms_median"]), ("stella", 900))
        self.assertIn(row["carte"]["noeud"], ("arcade1", "arcade2"))
        self.assertIn(("back", ["robin"], ["ludorl82@vega.tptpt.in", "ludorl82@luna.tptpt.in"]), calls)
        self.assertEqual((vd.failed(results), len(results)), ([], n))
        self.assertIn(f"{n} modèles", self.notes[0][0])

    def test_the_speech_bench_holds_the_cards(self):
        fresh = dt.datetime.now(dt.timezone.utc).isoformat()
        results, calls = self.run_watch(**{"cartes-voix.json": {"banc": "voix", "date": fresh}})
        n = self.cat["veille"]["par_nuit"]
        # The CPU is measured, the cards wait for another night, nothing is paused and nothing is red.
        self.assertEqual((calls.count("job"), self.cards(calls), vd.failed(results)), (n, [], []))
        self.assertEqual([c for c in calls if isinstance(c, tuple) and c[0].startswith("voix/")], [])
        self.assertEqual(self.services["voix/stt"]["spec"]["replicas"], 1)
        self.assertEqual(len(vd.card_owed(self.cat, self.written["decision-etat.json"], "v1.2.0")), n)
        self.assertNotIn("cartes-voix.json", self.written)
        # A lease nobody gave back (a watch that died): the cards are free.
        old = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=4)).isoformat()
        _, calls = self.run_watch(**{"cartes-voix.json": {"banc": "voix", "date": old}})
        self.assertEqual(len(self.cards(calls)), n)

    def test_a_run_that_died_paused_is_repaired_by_the_next(self):
        done = {"mesures": {vd.key(m, "v1.2.0", self.cat): {"statut": "ok", "carte": "ok", "carte_noeud": "vega"}
                            for m in self.cat["modeles"]},
                "pause": {"services": {"voix/stt": 1, "voix/voix": 1}, "date": "2026-12-27T06:00:00+00:00"}}
        results, calls = self.run_watch(**{"decision-etat.json": done})
        self.assertEqual((results, calls), ([], [("voix/stt", 1), ("voix/voix", 1), "decision-etat.json"]))
        self.assertNotIn("pause", self.written["decision-etat.json"])

    def test_without_the_cuda_image_the_cpu_is_measured_and_the_card_is_owed(self):
        results, calls = self.run_watch(cuda=False)
        self.assertEqual((calls.count("job"), self.cards(calls)), (self.cat["veille"]["par_nuit"], []))
        self.assertEqual([c for c in calls if isinstance(c, tuple) and c[0].startswith("voix/")], [])
        state = self.written["decision-etat.json"]
        self.assertTrue(all("carte" not in m for m in state["mesures"].values()))
        self.assertEqual(len(vd.card_owed(self.cat, state, "v1.2.0")), self.cat["veille"]["par_nuit"])

    def measured_on_the_cpu(self):
        """Every model of the catalogue and one discovery, the way the nights before 2026-12-27 left them:
        some never on a card, the first on luna's."""
        models = self.cat["modeles"] + [{"id": "hf-x", "source": "o/x:Q8_0"}]
        state = {"mesures": {vd.key(m, "v1.2.0", self.cat): {"date": "d", "statut": "ok"} for m in models}}
        state["mesures"][vd.key(models[0], "v1.2.0", self.cat)]["carte"] = "ok"
        index = [{"modele": m["id"], "source": m["source"], "statut": "ok", "version": "v1.2.0", "questions": 1,
                  "usages": {"tout": {"justes": 47, "cas": 53, "ms_median": 900}}} for m in models[:-1]]
        return models, {"decision-etat.json": state, "decision-index.json": index}

    def test_models_measured_before_the_cards_get_their_card_job_alone_and_luna_is_not_touched(self):
        models, before = self.measured_on_the_cpu()
        n = self.cat["veille"]["par_nuit"]
        results, calls = self.run_watch(**before)
        self.assertEqual((calls.count("prepare"), calls.count("job"), len(self.cards(calls))), (0, 0, n))
        self.assertEqual([c for c in calls if isinstance(c, tuple) and c[0] == "back"], [])
        index, state = self.written["decision-index.json"], self.written["decision-etat.json"]
        # On the row the CPU wrote, not on a new one; the rest waits for the next night.
        self.assertEqual(len(index), len(models) - 1)
        self.assertEqual([("carte" in row) for row in index], [True] * n + [False] * (len(models) - 1 - n))
        self.assertEqual(index[0]["usages"]["tout"]["justes"], 47)
        self.assertEqual(len(vd.card_owed(self.cat, state, "v1.2.0")), len(models) - n)
        self.assertEqual(vd.failed(results), [])
        self.assertIn("6 modèles", self.notes[0][0])
        self.assertIn("47 justes sur 53, 0,9 s par décision ; carte : 5 justes, 900 ms", self.notes[0][1])
        # The night after: what is left, the discovery too, whose row was lost.
        results, calls = self.run_watch(**{"decision-etat.json": state, "decision-index.json": index})
        self.assertEqual(len(self.cards(calls)), len(models) - n)
        self.assertEqual(self.written["decision-index.json"][-1]["modele"], "hf-x")
        self.assertEqual(vd.card_owed(self.cat, self.written["decision-etat.json"], "v1.2.0"), [])
        self.assertEqual(self.run_watch(**{"decision-etat.json": self.written["decision-etat.json"]}), ([], []))

    def test_the_plan_starts_nothing(self):
        _, before = self.measured_on_the_cpu()
        self.assertEqual(self.run_watch(plan_only=True, **before), ([], []))

    def test_a_card_job_that_fails_is_red_and_one_that_does_not_fit_is_not(self):
        def job(status):
            return lambda job, marker: ({"modele": "m", "statut": status} if job["metadata"]["labels"]["banc/mode"] == "decision-carte"
                                        else {"modele": "m", "statut": "ok", "usages": {"tout": {"justes": 5, "cas": 6, "ms_median": 900}}})
        results, _ = self.run_watch(job=job("ne_rentre_pas"))
        self.assertEqual(vd.failed(results), [])
        first = self.cat["modeles"][0]["id"]
        self.assertEqual(vd.line(results[0]), f"{first} : 5 justes sur 6, 0,9 s par décision ; carte : ne_rentre_pas")
        self.assertEqual(self.written["decision-etat.json"]["mesures"][vd.key(self.cat["modeles"][0], "v1.2.0", self.cat)]["carte"],
                         "ne_rentre_pas")
        results, _ = self.run_watch(job=job("echec"))
        self.assertEqual(vd.failed(results), [m["id"] for m in self.cat["modeles"][:self.cat["veille"]["par_nuit"]]])
        results, calls = self.run_watch(job=lambda job, marker: None)  # no result line at all: no CPU row, so no card Job
        self.assertEqual((results[0]["statut"], "carte" in results[0], self.cards(calls)), ("echec", False, []))
        _, before = self.measured_on_the_cpu()                         # no result line from the card's Job
        results, _ = self.run_watch(job=lambda job, marker: None, **before)
        self.assertEqual(results[0]["carte"]["statut"], "echec")

    def test_without_the_block_the_bench_is_the_cpus_alone(self):
        cat = dict(self.cat, veille={k: v for k, v in self.cat["veille"].items() if k != "carte"})
        with mock.patch.object(vd, "catalogue", lambda: cat):
            _, calls = self.run_watch()
        self.assertEqual((calls.count("job"), self.cards(calls)), (cat["veille"]["par_nuit"], []))
        self.assertTrue(all("carte" not in m for m in self.written["decision-etat.json"]["mesures"].values()))

    def test_the_guests_come_back_even_when_a_job_blows_up(self):
        def boom(job, marker):
            raise RuntimeError("the API server is away")
        error, calls = self.run_watch(job=boom)
        self.assertIsInstance(error, RuntimeError)
        self.assertEqual([c[0] for c in calls if isinstance(c, tuple)], ["back"])

    def test_the_speech_models_come_back_even_when_a_card_job_blows_up(self):
        def boom(job, marker):
            raise RuntimeError("the API server is away")
        _, before = self.measured_on_the_cpu()
        error, calls = self.run_watch(job=boom, **before)
        self.assertIsInstance(error, RuntimeError)
        self.assertEqual([c for c in calls if isinstance(c, tuple) and c[0].startswith("voix/")],
                         [("voix/stt", 0), ("voix/voix", 0), ("voix/stt", 1), ("voix/voix", 1)])
        self.assertLessEqual(len(self.cards(calls)), 2)       # what had not started never does
        self.assertNotIn("pause", self.written["decision-etat.json"])
        self.assertEqual(self.written["cartes-voix.json"], {})

    def test_a_guest_that_does_not_come_back_is_red(self):
        results, _ = self.run_watch(left=["robin"])
        self.assertEqual(vd.failed(results), ["stella"])
        self.assertIn("robin", results[-1]["erreur"])
        self.assertEqual(vd.line(results[0]), f"{self.cat['modeles'][0]['id']} : 5 justes sur 6, 0,9 s par décision ; carte : 5 justes, 900 ms")

    def test_a_node_that_is_not_emptied_is_red_and_nothing_runs(self):
        def busy(target, log):
            raise vd.Busy("l'hôte n'a pas été vidé")
        results, calls = self.run_watch(prepare=busy)
        self.assertEqual((calls, vd.failed(results)), (["notify"], ["stella"]))

    def test_the_card_jobs_leave_an_arcade_in_game_mode_alone(self):
        before = {"decision-etat.json": {"mesures": {vd.key(m, "v1.2.0", self.cat): {"statut": "ok"}
                                                      for m in self.cat["modeles"][:2]}}}
        _, calls = self.run_watch(playing={"arcade1"}, **before)
        self.assertEqual(set(self.cards(calls)), {"arcade2"})
        # Both in game mode: no card Job, and the house's speech is not paused.
        _, calls = self.run_watch(playing={"arcade1", "arcade2"}, **before)
        self.assertEqual(self.cards(calls), [])
        self.assertEqual([c for c in calls if isinstance(c, tuple) and c[0].startswith("voix/")], [])

    def test_a_card_job_evicted_by_a_game_is_owed_again(self):
        m = self.cat["modeles"][0]
        before = {"decision-etat.json": {"mesures": {vd.key(m, "v1.2.0", self.cat): {"statut": "ok"}}}}
        playing = set()

        def evicted(manifest, marker):               # the game starts while the Job runs
            playing.add(manifest["spec"]["template"]["spec"]["nodeSelector"]["kubernetes.io/hostname"])
            return None
        _, calls = self.run_watch(playing=playing, job=evicted, **before)
        self.assertEqual(len(self.cards(calls)), 1)
        state = self.written.get("decision-etat.json") or before["decision-etat.json"]
        self.assertNotIn("carte", state["mesures"][vd.key(m, "v1.2.0", self.cat)])

    def test_the_line_keeps_the_dot_of_a_model_name(self):
        r = {"modele": "kev-0.8b", "statut": "ok", "usages": {"tout": {"justes": 35, "cas": 53, "ms_median": 253}}}
        self.assertEqual(vd.line(r), "kev-0.8b : 35 justes sur 53, 0,3 s par décision")

    def test_what_is_red(self):
        self.assertEqual(vd.failed([{"modele": "a", "statut": "echec"}, {"modele": "b", "statut": "echec", "decouvert": True},
                                    {"modele": "c", "statut": "ne_rentre_pas"},
                                    {"modele": "d", "statut": "ok", "archive_erreur": "plein"},
                                    {"modele": "e", "statut": "ok", "carte": {"statut": "echec"}},
                                    {"modele": "f", "statut": "ok", "carte": {"statut": "ne_rentre_pas"}},
                                    {"modele": "g", "statut": "ok", "carte": {"statut": "echec"}, "decouvert": True},
                                    {"modele": "h", "statut": "ok", "carte": "NVIDIA GeForce RTX 3060"},      # set of the day
                                    {"modele": "i", "statut": "echec", "carte": "NVIDIA GeForce RTX 3060"}]),
                         ["a", "d", "e", "i"])


if __name__ == "__main__":
    unittest.main()
