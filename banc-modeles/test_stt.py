"""Offline tests of the two speech benches: the scoring of stt.py and the
catalogues (stdlib only)."""
import datetime as dt
import json
import os
import shutil
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stt  # noqa: E402
import veille_voix  # noqa: E402
import voix_cache  # noqa: E402


class Numbers(unittest.TestCase):
    def test_french_numbers(self):
        for n, words in {0: "zéro", 16: "seize", 17: "dix-sept", 21: "vingt et un", 42: "quarante-deux",
                         70: "soixante-dix", 71: "soixante et onze", 80: "quatre-vingts", 85: "quatre-vingt-cinq",
                         91: "quatre-vingt-onze", 99: "quatre-vingt-dix-neuf", 100: "cent", 137: "cent trente-sept",
                         200: "deux cents", 250: "deux cent cinquante", 1000: "mille", 1995: "mille neuf cent quatre-vingt-quinze",
                         2026: "deux mille vingt-six", 80000: "quatre-vingt mille"}.items():
            self.assertEqual(stt.number(n), words)


class Normalise(unittest.TestCase):
    def same(self, a, b):
        self.assertEqual(stt.normalise(a), stt.normalise(b))

    def test_digits_and_words_are_the_same_answer(self):
        self.same("Mets une minuterie de 12 minutes.", "mets une minuterie de douze minutes")
        self.same("à 7 h 42", "À sept heures quarante-deux")
        self.same("30 %", "trente pour cent")
        self.same("137,85 $", "cent trente-sept dollars quatre-vingt-cinq")
        self.same("Appelle au 450 555-0142.", "appelle au quatre cent cinquante cinq cent cinquante-cinq zéro un quatre deux")
        self.same("le 450 555 0142", "le quatre cent cinquante cinq cent cinquante-cinq zéro un quatre deux")
        self.same("200 mètres", "deux cents mètres")
        self.same("en 1 995", "en mille neuf cent quatre-vingt-quinze")

    def test_punctuation_and_elisions(self):
        self.same("L’hyperbole, est-ce beau ?", "l'hyperbole est ce beau")
        self.same("des œufs", "des oeufs")

    def test_a_different_word_stays_different(self):
        self.assertNotEqual(stt.normalise("mets la table"), stt.normalise("mais la table"))


class Score(unittest.TestCase):
    def test_wer_is_errors_over_reference_words(self):
        s = stt.score([{"ref": "ouvre les stores du bureau", "hyp": "Ouvre l'estor du bureau."},
                       {"ref": "allume la lumière", "hyp": "allume la lumière"}])
        # « les stores » -> « l estor »: two substitutions over eight words.
        self.assertEqual((s["mots"], s["wer"], s["exactes"]), (8, 0.25, 1))

    def test_an_empty_transcript_is_all_wrong(self):
        self.assertEqual(stt.score([{"ref": "un deux trois", "hyp": ""}])["wer"], 1.0)

    def test_keys(self):
        row = {"ref": "Mets la lumière à trente pour cent pis ferme le sous-sol.",
               "hyp": "Mets la lumière à 30 % puis ferme le sous-sol", "cles": ["30|trente", "pis|puis", "sous-sol", "cuisine"]}
        s = stt.score([row])
        self.assertEqual((s["cles"], s["cles_ok"]), (4, 3))
        # A key is a whole word: « char » is not in « charger ».
        self.assertEqual(stt.keys_found(["char"], stt.normalise("il faut charger")), 0)


class Catalogue(unittest.TestCase):
    def test_every_model_names_a_known_engine_and_a_pinned_revision(self):
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stt-catalogue.json")) as f:
            c = json.load(f)
        ids = [m["id"] for m in c["modeles"]]
        self.assertEqual(len(ids), len(set(ids)))
        for m in c["modeles"]:
            self.assertIn(m["adaptateur"], stt.ENGINES)
            self.assertRegex(m["revision"], r"^[0-9a-f]{40}$")
        self.assertTrue(all("==" in d for d in c["deps"]))


class Synthesis(unittest.TestCase):
    def test_the_synthesis_catalogue_and_its_sentences(self):
        import tts
        here = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(here, "tts-catalogue.json")) as f:
            c = json.load(f)
        with open(os.path.join(here, "tts-phrases.json")) as f:
            sentences = json.load(f)["phrases"]
        ids = [m["id"] for m in c["modeles"]]
        self.assertEqual(len(ids), len(set(ids)))
        for m in c["modeles"]:
            self.assertIn(m["adaptateur"], tts.ENGINES)
            self.assertTrue(all("==" in d for d in m["deps"]))
        self.assertEqual(len({s["id"] for s in sentences}), len(sentences))
        # An engine that speaks in one piece is heard when it is done.
        self.assertEqual(tts.spoken(([0.0], 24000), 1, clock=lambda: 3), ([0.0], 24000, 2))
        said = {s["id"]: tts.spell(s["texte"]) for s in sentences}
        self.assertEqual(said["t05"], "Le prochain autobus passe à sept heures quarante-deux, t'as le temps de finir ton café.")
        self.assertEqual(said["t21"], "Ça coûte quatre-vingt-dix-sept dollars et trente-cinq, taxes incluses.")
        self.assertEqual(said["t22"], "Le premier janvier deux mille vingt-sept, à zéro heure quinze, il faisait moins trente et un.")
        self.assertEqual(said["t23"], "Appelle au quatre cinq zéro, cinq cinq cinq, zéro un quatre deux, poste trois cent huit.")
        self.assertTrue(said["t09"].endswith("est à dix-neuf virgule cinq degrés."))
        self.assertFalse(any(c.isdigit() or c in "$%" for t in said.values() for c in t))
        # What is said and what is written must be the same answer for the scoring.
        for s in sentences:
            if s["id"] not in ("t21", "t23"):     # « et trente-cinq », digit by digit: said otherwise
                self.assertEqual(stt.normalise(said[s["id"]]), stt.normalise(s["texte"]), s["id"])
        # Every sentence must survive the scoring it will be read back with.
        self.assertTrue(all(stt.normalise(s["texte"]) for s in sentences))


class Watch(unittest.TestCase):
    """The night watch's speech side: what it finds, what it plans."""
    NOW = dt.datetime(2026, 12, 23, tzinfo=dt.timezone.utc)

    def hub(self, *models):
        base = {"createdAt": "2026-12-10T00:00:00.000Z", "downloads": 9000, "library_name": "transformers",
                "sha": "a" * 40, "safetensors": {"total": 600_000_000}, "tags": ["fr", "en"], "gated": False}
        return lambda url: [dict(base, **m) for m in models] if "filter=fr" in url else []

    def found(self, *models, state=None):
        return [m["depot"] for m in veille_voix.discoveries(veille_voix.catalogue(), state or {}, self.hub(*models), self.NOW)]

    def test_a_recent_french_model_is_found(self):
        self.assertEqual(self.found({"id": "acme/Parole-1"}), ["acme/Parole-1"])

    def test_what_is_left_out(self):
        self.assertEqual(self.found(
            {"id": "nvidia/parakeet-tdt-0.6b-v3"},                              # already in the catalogue
            {"id": "acme/parole-onnx"}, {"id": "acme/parole-gguf", "library_name": "gguf"},
            {"id": "acme/old", "createdAt": "2026-06-01T00:00:00.000Z"},
            {"id": "acme/unknown", "downloads": 3},
            {"id": "acme/huge", "safetensors": {"total": 30_000_000_000}},
            {"id": "acme/hindi", "tags": ["hi", "en"]},
            {"id": "acme/untagged", "tags": ["asr"]},                           # not a followed author
            {"id": "acme/gated", "gated": "auto"}), [])
        self.assertEqual(self.found({"id": "acme/Parole-1"}, state={"decouverts": {"acme/Parole-1": "x"}}), [])

    def test_an_untagged_model_of_a_followed_author_is_tried(self):
        self.assertEqual(self.found({"id": "nvidia/new-asr", "tags": ["asr"]}), ["nvidia/new-asr"])

    def test_plan_is_the_catalogue_first_then_never_twice(self):
        cat = veille_voix.catalogue()
        new = {"id": "hf-parole-1", "depot": "acme/Parole-1", "revision": "a" * 40, "adaptateur": "pipeline", "decouvert": True}
        first = veille_voix.plan(cat, {}, [new])
        self.assertEqual([m["id"] for m in first], [m["id"] for m in cat["modeles"]][:cat["veille"]["par_nuit"]])
        done = {"mesures": {veille_voix.key(m, cat["veille"]["jeu"]): {} for m in cat["modeles"]}}
        self.assertEqual(veille_voix.plan(cat, done, [new]), [new])
        done["mesures"][veille_voix.key(new, cat["veille"]["jeu"])] = {}
        self.assertEqual(veille_voix.plan(cat, done, [new]), [])

    def test_the_job_of_a_found_model_carries_its_whole_entry(self):
        new = {"id": "hf-parole-1", "depot": "acme/Parole-1", "revision": "a" * 40, "adaptateur": "pipeline", "decouvert": True}
        job = veille_voix.manifest(new, "cv-qc-v1", "arcade2", self.NOW)
        box = job["spec"]["template"]["spec"]["containers"][0]
        env = {e["name"]: e["value"] for e in box["env"]}
        self.assertEqual(json.loads(env["VOIX_MODELE"])["depot"], "acme/Parole-1")
        self.assertEqual((env["VOIX_JEU"], box["command"][-1]), ("cv-qc-v1", "/banc/stt.py"))
        self.assertRegex(job["metadata"]["name"], r"^[a-z0-9-]{1,50}$")
        self.assertNotIn("@", json.dumps(job))
        self.assertEqual(len(job["spec"]["template"]["spec"]["volumes"]), 2)       # no NAS unless asked
        self.assertIn("kubernetes.io/ingress-bandwidth", job["spec"]["template"]["metadata"]["annotations"])

    def test_the_nas_is_mounted_only_when_asked_and_cleanup_takes_no_card(self):
        job = veille_voix.manifest({"id": "menage", "revision": ""}, "", "arcade2", self.NOW, nas=True, mode="menage")
        spec = job["spec"]["template"]["spec"]
        env = {e["name"]: e["value"] for e in spec["containers"][0]["env"]}
        self.assertEqual((env["VOIX_MODE"], env["NVIDIA_VISIBLE_DEVICES"]), ("menage", "void"))
        self.assertEqual(spec["volumes"][-1]["nfs"]["path"], "/modeles")
        self.assertEqual(spec["containers"][0]["volumeMounts"][-1]["mountPath"], "/archive")

    def test_a_result_line(self):
        self.assertEqual(veille_voix.line({"modele": "m", "statut": "ok", "wer": 0.0696, "delai_median_s": 0.077,
                                           "vram_pic_mio": 1286}), "m : 7,0 % d'erreur, 0,077 s par phrase, 1,3 Go")


class Run(unittest.TestCase):
    """One run of the watch, with the cluster and the bucket played."""
    NOW = dt.datetime(2026, 12, 24, tzinfo=dt.timezone.utc)

    def watch(self, answers, state=None, plan_only=False, replicas=1, calls=None, elsewhere="stella", extra=None,
              playing=()):
        files = {"voix-etat.json": state or {}, "voix-index.json": [], **(extra or {})}
        jobs, sent = [], []
        services = {name: {"spec": {"replicas": replicas}, "status": {"replicas": replicas}}
                    for name in ("voix/stt", "voix/voix", "frigate/frigate", "bge-m3/bge-m3")}
        calls = [] if calls is None else calls

        class V:
            NOW, PLAN_ONLY = self.NOW, plan_only
            log = staticmethod(lambda msg: None)
            get_json = staticmethod(lambda url: [])
            nas_answers = staticmethod(lambda: False)
            s3_read = staticmethod(lambda key, default: files.get(key, default))
            s3_write = staticmethod(lambda key, obj: files.__setitem__(key, json.loads(json.dumps(obj))))
            notify = staticmethod(lambda title, body: sent.append((title, body)))

            @staticmethod
            def k8s(method, path, body=None):
                if path.startswith("/api/v1/nodes/"):    # game mode: the taint of an arcade
                    node = path.rsplit("/", 1)[1]
                    return {"spec": {"taints": [{"key": "jeu", "value": "actif", "effect": "NoExecute"}]
                                     if node in playing else []}}
                if "/pods?" in path:             # where a service with si_pod runs
                    return {"items": [{"spec": {"nodeName": elsewhere}}]}
                start, namespace, kind, name, end = path.rsplit("/", 4)
                assert (start, kind, end) == ("/apis/apps/v1/namespaces", "deployments", "scale"), path
                name = f"{namespace}/{name}"
                service = services[name]         # KeyError: a Deployment the watch may not touch
                if method == "PUT":
                    service["spec"]["replicas"] = service["status"]["replicas"] = body["spec"]["replicas"]
                    calls.append((name, body["spec"]["replicas"]))
                return json.loads(json.dumps(service))

            @staticmethod
            def run_job_raw(job, marker):
                jobs.append(job)
                calls.append("job")
                if isinstance(answers[0], Exception):
                    raise answers.pop(0)
                return answers.pop(0)
        return veille_voix.run(V), files, jobs, sent

    def test_a_run_measures_writes_and_tells(self):
        cat = veille_voix.catalogue()
        first = cat["modeles"][0]["id"]
        ok = {"modele": first, "statut": "ok", "wer": 0.07, "delai_median_s": 0.1, "vram_pic_mio": 1024}
        results, files, jobs, sent = self.watch([ok, None])
        self.assertEqual(len(jobs), cat["veille"]["par_nuit"])
        self.assertEqual([r["statut"] for r in results], ["ok", "echec"])
        self.assertEqual(len(files["voix-index.json"]), 2)
        self.assertEqual(len(files["voix-etat.json"]["mesures"]), 2)
        self.assertEqual(len(sent), 1)
        self.assertNotIn("nuit", sent[0][0])
        self.assertEqual(veille_voix.failed(results), [cat["modeles"][1]["id"]])

    def test_a_plan_starts_nothing(self):
        results, files, jobs, sent = self.watch([], plan_only=True)
        self.assertEqual((results, jobs, sent), ([], [], []))

    def test_nothing_new_and_a_recent_cleanup_start_nothing(self):
        cat = veille_voix.catalogue()
        state = {"mesures": {veille_voix.key(m, cat["veille"]["jeu"]): {} for m in cat["modeles"]},
                 "menage": self.NOW.isoformat()}
        results, files, jobs, sent = self.watch([], state=state)
        self.assertEqual((results, jobs, sent), ([], [], []))

    def test_the_speech_bench_only_runs_on_its_own_nodes(self):
        cat = veille_voix.catalogue()["veille"]
        self.assertEqual(cat["noeuds_permis"], ["arcade1", "arcade2"])
        self.assertIn(cat["noeud"], cat["noeuds_permis"])
        m = {"id": "x", "revision": ""}
        for node in cat["noeuds_permis"]:
            for script in ("stt", "tts"):
                job = veille_voix.manifest(m, "cv-qc-v1", node, self.NOW, script=script)
                self.assertEqual(job["spec"]["template"]["spec"]["nodeSelector"], {"kubernetes.io/hostname": node})
                self.assertEqual([t["key"] for t in job["spec"]["template"]["spec"]["tolerations"]], ["dedicated"])
        with self.assertRaises(ValueError):
            veille_voix.manifest(m, "cv-qc-v1", "bob", self.NOW)

    ROW = {"modele": "hf-parakeet-tdt-0.6b-v3", "depot": "nvidia/parakeet-tdt-0.6b-v3", "jeu": "cv-qc-v1",
           "date": "2026-12-23T05:30:00+00:00", "noeud": "vega", "carte": "NVIDIA GeForce RTX 3050",
           "carte_mio": 6144, "statut": "ok", "clips": 400, "wer": 0.0696, "cer": 0.025, "exactes": 249,
           "delai_median_s": 0.075, "delai_p90_s": 0.092, "temps_reel": 77.0, "chargement_s": 12.8,
           "vram_pic_mio": 1286, "erreur": "x", "torch": "2.16", "occupe_avant_mio": 900, "du_nas": True}

    def test_what_holds_the_speech_cards_steps_aside_for_a_measurement(self):
        cat = veille_voix.catalogue()
        # The house's speech models, wherever they run. Frigate and bge-m3 are
        # pinned to stella's card, which is not a speech node: not in the list.
        self.assertEqual({(t.get("si_pod"), t["namespace"], t["deployment"]) for t in cat["veille"]["pause"]},
                         {(None, "voix", "stt"), (None, "voix", "voix")})
        for t in cat["veille"]["pause"]:         # the Role that lets the watch scale it is in the same commit
            rbac = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", t["namespace"], "rbac-banc.yaml"), encoding="utf-8").read()
            self.assertIn(f'"{t["deployment"]}"', rbac.split("resourceNames:")[1].split("\n")[0])
        down = [(f"{t['namespace']}/{t['deployment']}", 0) for t in cat["veille"]["pause"]]
        up = [(name, 1) for name, _ in down]
        ok = {"modele": cat["modeles"][0]["id"], "statut": "ok", "wer": 0.07, "delai_median_s": 0.1, "vram_pic_mio": 1024}
        calls = []
        _, files, _, _ = self.watch([dict(ok), dict(ok)], calls=calls)
        self.assertEqual(calls, down + ["job", "job"] + up)
        self.assertNotIn("pause", files["voix-etat.json"])
        calls = []                                   # a Job that blows up: the service still comes back
        with self.assertRaises(OSError):
            self.watch([OSError("api")], calls=calls)
        self.assertEqual(calls, down + ["job"] + up)
        # A service with si_pod steps aside only when a pod of it is on a speech node.
        tenant = {"si_pod": "app=frigate", "namespace": "frigate", "deployment": "frigate"}
        watch = {**cat["veille"], "pause": [tenant]}

        class V:
            k8s = staticmethod(lambda method, path, body=None: {"items": [{"spec": {"nodeName": "arcade2"}}]})
        self.assertTrue(veille_voix.holds_a_speech_card(V, watch, tenant))
        V.k8s = staticmethod(lambda method, path, body=None: {"items": [{"spec": {"nodeName": "stella"}}]})
        self.assertFalse(veille_voix.holds_a_speech_card(V, watch, tenant))
        calls = []                                   # stopped by someone else: left alone
        self.watch([dict(ok), dict(ok)], replicas=0, calls=calls)
        self.assertEqual(calls, ["job", "job"])

    def test_an_arcade_in_game_mode_is_left_alone(self):
        cat = veille_voix.catalogue()
        first, other = cat["veille"]["noeud"], next(n for n in cat["veille"]["noeuds_permis"] if n != cat["veille"]["noeud"])
        ok = {"modele": cat["modeles"][0]["id"], "statut": "ok", "wer": 0.07, "delai_median_s": 0.1, "vram_pic_mio": 1024}
        node_of = lambda job: job["spec"]["template"]["spec"]["nodeSelector"]["kubernetes.io/hostname"]
        _, _, jobs, _ = self.watch([dict(ok), dict(ok)])
        self.assertEqual({node_of(j) for j in jobs}, {first})
        _, files, jobs, _ = self.watch([dict(ok), dict(ok)], playing={first})      # the other arcade's card
        self.assertEqual({node_of(j) for j in jobs}, {other})
        self.assertEqual({m["noeud"] for m in files["voix-etat.json"]["mesures"].values()}, {other})
        calls = []                                   # both: nothing measured, nothing paused, nobody told
        results, files, jobs, sent = self.watch([], playing={first, other}, calls=calls)
        self.assertEqual((results, jobs, sent, calls), ([], [], [], []))
        self.assertNotIn("mesures", files["voix-etat.json"])

    def test_a_job_evicted_by_a_game_is_not_a_measurement(self):
        cat = veille_voix.catalogue()
        playing, calls = set(), []
        gone = {"modele": cat["modeles"][0]["id"], "statut": "echec", "erreur": "aucun résultat dans le journal"}

        class Starts(list):                          # the game starts while the first Job runs
            def pop(self, i):
                playing.add(cat["veille"]["noeud"])
                return list.pop(self, i)
        results, files, jobs, sent = self.watch(Starts([None, dict(gone)]), playing=playing, calls=calls)
        self.assertEqual((results, len(jobs), sent), ([], 1, []))
        self.assertNotIn("mesures", files["voix-etat.json"])          # asked again another night
        self.assertEqual(calls[-2:], [("voix/stt", 1), ("voix/voix", 1)])  # and the house's speech is back

    def test_a_run_that_died_paused_is_repaired_by_the_next(self):
        cat = veille_voix.catalogue()
        state = {"mesures": {veille_voix.key(m, cat["veille"]["jeu"]): {} for m in cat["modeles"]},
                 "menage": self.NOW.isoformat(), "pause": {"replicas": 1, "date": "2026-12-24T00:00:00+00:00"}}
        calls = []
        _, files, jobs, _ = self.watch([], state=state, replicas=0, calls=calls)
        self.assertEqual((calls, jobs), ([("voix/stt", 1)], []))     # a note from before both were paused
        self.assertNotIn("pause", files["voix-etat.json"])
        state["pause"] = {"services": {"voix/stt": 1, "voix/voix": 1}, "date": "2026-12-25T00:00:00+00:00"}
        calls = []
        _, files, jobs, _ = self.watch([], state=state, replicas=0, calls=calls)
        self.assertEqual((calls, jobs), ([("voix/stt", 1), ("voix/voix", 1)], []))
        self.assertNotIn("pause", files["voix-etat.json"])

    def test_the_decision_bench_holds_the_cards(self):
        cat = veille_voix.catalogue()
        ok = {"modele": cat["modeles"][0]["id"], "statut": "ok", "wer": 0.07, "delai_median_s": 0.1, "vram_pic_mio": 1024}
        lease = lambda **age: {"banc": "decision", "date": (dt.datetime.now(dt.timezone.utc) - dt.timedelta(**age)).isoformat()}
        calls = []                                   # measuring: nothing starts, and a dead note of ours waits too
        state = {"pause": {"services": {"voix/stt": 1}, "date": "2026-12-27T00:00:00+00:00"}}
        results, files, jobs, _ = self.watch([dict(ok)], state=state, replicas=0, calls=calls,
                                             extra={"cartes-voix.json": lease(minutes=10)})
        self.assertEqual((results, jobs, calls), ([], [], []))
        self.assertEqual(files["cartes-voix.json"]["banc"], "decision")
        calls = []                                   # a lease nobody gave back: the cards are free, and given back after
        _, files, jobs, _ = self.watch([dict(ok), dict(ok)], calls=calls, extra={"cartes-voix.json": lease(hours=4)})
        self.assertEqual((len(jobs), files["cartes-voix.json"]), (2, {}))
        calls = []                                   # its run died with the speech models down: put back here
        theirs = {"mesures": {}, "pause": {"services": {"voix/stt": 1, "voix/voix": 1}, "date": "2026-12-27T06:00:00+00:00"}}
        state = {"mesures": {veille_voix.key(m, cat["veille"]["jeu"]): {} for m in cat["modeles"]}, "menage": self.NOW.isoformat()}
        _, files, jobs, _ = self.watch([], state=state, replicas=0, calls=calls, extra={"decision-etat.json": theirs})
        self.assertEqual((calls, jobs), ([("voix/stt", 1), ("voix/voix", 1)], []))
        self.assertEqual(files["decision-etat.json"], {"mesures": {}})

    def test_the_public_row_is_an_allowlist(self):
        cat = veille_voix.catalogue()
        self.assertEqual(veille_voix.public_row(self.ROW, cat), {
            "date": "2026-12-23", "modele": "parakeet-tdt-0.6b-v3", "depot": "nvidia/parakeet-tdt-0.6b-v3",
            "jeu": "cv-qc-v1", "carte": "RTX 3050", "carte_go": 6, "statut": "ok", "clips": 400, "wer": 0.0696,
            "cer": 0.025, "exactes": 249, "delai_median_s": 0.075, "delai_p90_s": 0.092, "temps_reel": 77.0,
            "chargement_s": 12.8, "vram_pic_mio": 1286})
        no_fit = veille_voix.public_row({**self.ROW, "statut": "ne_rentre_pas", "erreur": "CUDA out of memory"}, cat)
        self.assertEqual(sorted(no_fit), ["carte", "carte_go", "date", "depot", "jeu", "modele", "statut"])
        before_the_node = {k: v for k, v in self.ROW.items() if k != "noeud"}
        self.assertIsNotNone(veille_voix.public_row(before_the_node, cat))

    def test_what_the_public_file_leaves_out(self):
        cat = veille_voix.catalogue()
        for change in ({"carte": "NVIDIA GeForce RTX 3060 Laptop GPU"}, {"carte": "NVIDIA GeForce RTX 3060"},
                       {"carte": None}, {"carte_mio": None}, {"noeud": "bob"}, {"statut": "echec"},
                       {"jeu": "maison"}, {"modele": "<script>"}, {"depot": "not a repo"}, {"wer": "0.07"},
                       {"date": "yesterday"}):
            self.assertIsNone(veille_voix.public_row({**self.ROW, **change}, cat), change)

    def test_the_public_file_keeps_the_latest_row_of_a_model_and_card(self):
        cat = veille_voix.catalogue()
        newer = {**self.ROW, "date": "2026-12-26T05:30:00+00:00", "wer": 0.06}
        bigger = {**self.ROW, "carte_mio": 8192, "noeud": "stella"}
        laptop = {**self.ROW, "carte": "NVIDIA GeForce RTX 3060 Laptop GPU", "noeud": "stella"}
        public = veille_voix.public_file([newer, self.ROW, bigger, laptop], cat, "now")
        self.assertEqual([(r["carte_go"], r["wer"]) for r in public["mesures"]], [(6, 0.06), (8, 0.0696)])
        self.assertEqual((public["schema"], public["genere"], public["jeux"]), (1, "now", ["cv-qc-v1"]))
        self.assertNotIn("vega", json.dumps(public))
        # The same cards on the arcades since the re-deal; another node, never.
        arcade = veille_voix.public_file([{**self.ROW, "carte_mio": 8192, "noeud": "arcade1"}], cat, "now")
        self.assertEqual([r["carte_go"] for r in arcade["mesures"]], [8])
        self.assertEqual(veille_voix.public_file([{**self.ROW, "noeud": "bob"}], cat, "now")["mesures"], [])

    def test_publishing_uploads_then_reads_back(self):
        cat, sent = veille_voix.catalogue(), []

        class V:
            PLAN_ONLY = False
            log = staticmethod(lambda msg: None)
            upload_r2 = staticmethod(lambda body, target: sent.append((json.loads(body), target)) or True)
            get_json = staticmethod(lambda url: {"genere": sent[-1][0]["genere"]})
        env = {"BANC_VOIX_PUBLIC_R2": "s3://b/banc/voix.json", "BANC_VOIX_PUBLIC_URL": "https://x/banc/voix.json"}
        old = {k: os.environ.get(k) for k in env}
        try:
            for k in env:
                os.environ.pop(k, None)
            self.assertTrue(veille_voix.publish(V, [self.ROW], cat))       # no target: nothing to do
            self.assertEqual(sent, [])
            os.environ.update(env)
            self.assertTrue(veille_voix.publish(V, [self.ROW], cat))
            self.assertEqual((len(sent[0][0]["mesures"]), sent[0][1]), (1, "s3://b/banc/voix.json"))
            V.get_json = staticmethod(lambda url: {"genere": "older"})
            self.assertFalse(veille_voix.publish(V, [self.ROW], cat))      # the site still serves the old file
            V.upload_r2 = staticmethod(lambda body, target: False)
            self.assertFalse(veille_voix.publish(V, [self.ROW], cat))
        finally:
            for k, v in old.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

    def test_what_did_not_fit_is_asked_again_on_another_card(self):
        cat = veille_voix.catalogue()
        node, m = cat["veille"]["noeud"], cat["modeles"][0]
        done = {"mesures": {veille_voix.key(x, cat["veille"]["jeu"]): {"statut": "ok"} for x in cat["modeles"]}}
        k = veille_voix.key(m, cat["veille"]["jeu"])
        done["mesures"][k] = {"statut": "ne_rentre_pas", "noeud": "another"}
        self.assertEqual(veille_voix.plan(cat, done, []), [m])
        done["mesures"][k] = {"statut": "ne_rentre_pas", "noeud": node}
        self.assertEqual(veille_voix.plan(cat, done, []), [])

    def test_a_found_model_that_does_not_load_is_not_a_failure(self):
        self.assertEqual(veille_voix.failed([{"modele": "hf-x", "statut": "echec", "decouvert": True},
                                             {"modele": "y", "statut": "ne_rentre_pas"}]), [])


class Cache(unittest.TestCase):
    """The node's cache and its NAS copy, on two temporary folders."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        voix_cache.CACHE, voix_cache.ARCHIVE = self.tmp.name + "/cache", self.tmp.name + "/archive/voix"
        os.makedirs(self.tmp.name + "/archive")
        self.unit = voix_cache.hf_unit("acme/Parole-1")
        self.make(self.unit)

    def make(self, unit, days_ago=0):
        # The way Hugging Face lays a model out: snapshot -> the model's blobs -> the shared store.
        root, name = f"{voix_cache.CACHE}/{unit}", unit.replace("/", "-")
        os.makedirs(f"{root}/blobs")
        os.makedirs(f"{root}/snapshots/rev")
        os.makedirs(f"{voix_cache.CACHE}/hf/hub/blobs/ab", exist_ok=True)
        with open(f"{voix_cache.CACHE}/hf/hub/blobs/ab/{name}", "w") as f:
            f.write("x" * 1000)
        os.symlink(f"{voix_cache.CACHE}/hf/hub/blobs/ab/{name}", f"{root}/blobs/poids")
        os.symlink("../../blobs/poids", f"{root}/snapshots/rev/model.safetensors")
        voix_cache.touch(unit)
        old = time.time() - days_ago * 86400
        os.utime(f"{voix_cache.CACHE}/{unit}/.utilise", (old, old))

    def test_kept_once_then_taken_from_the_nas(self):
        self.assertTrue(voix_cache.keep(self.unit, 1))
        self.assertFalse(voix_cache.keep(self.unit, 1))                       # already there
        self.assertFalse(voix_cache.restore(self.unit))                       # the node has it
        shutil.rmtree(f"{voix_cache.CACHE}/{self.unit}")
        self.assertTrue(voix_cache.restore(self.unit))
        weights = f"{voix_cache.CACHE}/{self.unit}/snapshots/rev/model.safetensors"
        self.assertFalse(os.path.islink(weights))                             # the weights themselves, not a link
        self.assertEqual(os.path.getsize(weights), 1000)
        self.assertEqual(voix_cache.size(f"{voix_cache.ARCHIVE}/{self.unit}"), 1000)   # once, not per link
        self.assertFalse(os.path.exists(f"{voix_cache.CACHE}/{self.unit}/.complet"))

    def test_an_interrupted_copy_is_not_a_copy(self):
        shutil.copytree(f"{voix_cache.CACHE}/{self.unit}", f"{voix_cache.ARCHIVE}/{self.unit}")
        shutil.rmtree(f"{voix_cache.CACHE}/{self.unit}")
        self.assertFalse(voix_cache.restore(self.unit))                       # no « .complet »

    def test_the_archive_has_a_ceiling(self):
        self.assertFalse(voix_cache.keep(self.unit, 0.0000001))
        self.assertFalse(voix_cache.archived(self.unit))

    def test_without_the_nas_nothing_breaks(self):
        shutil.rmtree(self.tmp.name + "/archive")
        self.assertFalse(voix_cache.keep(self.unit, 1))
        self.assertFalse(voix_cache.restore("jeux/absent"))

    def test_cleanup(self):
        self.make("jeux/archive-vieux", days_ago=8)
        voix_cache.keep("jeux/archive-vieux", 1)
        self.make("jeux/pas-archive", days_ago=8)
        self.make("deps/vieilles", days_ago=31)
        self.make("fichiers/acme/ce-soir", days_ago=40)
        gone = voix_cache.cleanup(7, 30, spare=("fichiers/acme/ce-soir",))
        # A NAS copy and a week without use; or a month without use. Never tonight's own.
        self.assertEqual(gone, ["deps/vieilles", "jeux/archive-vieux"])
        self.assertTrue(voix_cache.archived("jeux/archive-vieux"))            # the NAS copy stays
        self.assertEqual(voix_cache.units(), ["fichiers/acme/ce-soir", self.unit, "jeux/pas-archive"])

    def test_cleanup_empties_the_shared_store_of_what_nothing_points_to(self):
        self.make(voix_cache.hf_unit("acme/Vieux"), days_ago=40)
        store = f"{voix_cache.CACHE}/hf/hub/blobs/ab"
        for f in os.listdir(store):
            os.utime(f"{store}/{f}", (time.time() - 2 * 86400,) * 2)
        self.assertEqual(voix_cache.cleanup(7, 30), [voix_cache.hf_unit("acme/Vieux")])
        self.assertEqual(os.listdir(store), [self.unit.replace("/", "-")])


if __name__ == "__main__":
    unittest.main()
