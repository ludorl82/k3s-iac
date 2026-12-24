"""Offline tests of the bench: which file it measures, and which quantization
it publishes. Standard library only."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

os.environ.update(BANC_SOURCE="o/r:Q4_K_M", BANC_URL="http://x")
import banc  # noqa: E402
import veille  # noqa: E402

DISCOVERIES = veille.discoveries  # some tests replace it
VERSION = veille.version_to_measure


def tree(*paths):
    return [{"type": "file", "path": p, "size": 1} for p in paths]


class Files(unittest.TestCase):
    def pick(self, quant, *paths):
        banc.http = lambda *a, **k: tree(*paths)
        return [f["path"] for f in banc.gguf_files("o/r", quant)]

    def test_draft_model_is_never_the_model(self):
        muse = ("Muse-30B-UD-Q4_K_XL.gguf", "dflash-Muse-30B-Q4_K_M.gguf", "mmproj-Muse-30B-Q4_K_M.gguf")
        self.assertEqual(self.pick("Q4_K_M", *muse), [])
        self.assertEqual(self.pick("UD-Q4_K_XL", *muse), ["Muse-30B-UD-Q4_K_XL.gguf"])

    def test_mtp_directory(self):
        self.assertEqual(self.pick("Q8_0", "MTP/mtp-Q-Q8_0.gguf", "Q8_0/Q-Q8_0-00002-of-00002.gguf",
                                   "Q8_0/Q-Q8_0-00001-of-00002.gguf"),
                         ["Q8_0/Q-Q8_0-00001-of-00002.gguf", "Q8_0/Q-Q8_0-00002-of-00002.gguf"])

    def test_a_model_may_have_such_a_word_in_its_name(self):
        self.assertEqual(self.pick("Q4_K_M", "Some-MTP-Draft-7B-Q4_K_M.gguf"), ["Some-MTP-Draft-7B-Q4_K_M.gguf"])


class Quantization(unittest.TestCase):
    def test_the_quantization_found_is_recorded(self):
        out = io.StringIO()
        with mock.patch.multiple(banc, SOURCE="o/r:Q4_K_M|Q8_0", fetch=mock.DEFAULT, check_room=mock.DEFAULT,
                                 gguf_files=lambda repo, q: tree("M-Q8_0.gguf") if q == "Q8_0" else []), \
                contextlib.redirect_stdout(out):
            banc.prefetch()
        line = [x for x in out.getvalue().splitlines() if x.startswith("BANC-RESULTAT ")][0]
        self.assertEqual(json.loads(line[14:])["quant"], "Q8_0")

    def test_ollama_is_neither_measured_nor_published(self):
        self.assertEqual(list(veille.CATALOG["moteurs"]), ["llamacpp"])
        old = {"date": "2026-12-22T05:00:12+00:00", "moteur": "ollama", "version": "0.40.25",
               "modele": "qwen3-8b", "config": "1x3060", "statut": "ok"}
        self.assertIsNone(veille.public_row(old))
        self.assertIsNotNone(veille.public_row({**old, "moteur": "llamacpp", "version": "b13409"}))

    def test_public_row(self):
        row = {"date": "2026-12-22T05:00:12+00:00", "moteur": "llamacpp", "version": "b13409",
               "modele": "qwen4-35b-a3b", "config": "3x3060", "statut": "ok"}
        for q in ("UD-Q4_K_XL", "Q4_K_M", "MXFP4"):
            self.assertEqual(veille.public_row({**row, "quant": q})["quant"], q)
        for q in ("<b>", "-x", "a b", "Q" * 21, None):
            self.assertNotIn("quant", veille.public_row({**row, "quant": q}))


class Discovery(unittest.TestCase):
    def find(self, repos, state=None):
        def answer(url, *a, **k):
            author = url.split("author=")[1].split("&")[0]
            return [{"id": r, "createdAt": veille.NOW.isoformat(), "downloads": 10**6,
                     "gguf": {"total": params}} for r, params in repos if r.startswith(author + "/")]
        with mock.patch.object(veille, "get_json", answer):
            return [m["decouvert"] for m in DISCOVERIES(state or {})]

    def test_a_measured_id_does_not_take_the_place(self):
        state = {"mesures": {"llamacpp|v1|hf-a-model|3x3060": "x"}}
        self.assertEqual(self.find([("unsloth/A-Model-GGUF", 8e9), ("unsloth/B-Model-GGUF", 8e9)], state),
                         ["unsloth/B-Model-GGUF"])

    def test_a_catalogue_model_is_not_discovered(self):
        self.assertEqual(self.find([("google/gemma-4-12B-it-qat-q4_0-gguf", 12e9),
                                    ("unsloth/Zed-GGUF", 8e9)]), ["unsloth/Zed-GGUF"])

    def test_drafts_and_tiny_models_are_left_out(self):
        self.assertEqual(self.find([("openbmb/A-15B-DSpark-GGUF", 8e9), ("openbmb/A-15B-mtp-GGUF", 8e9),
                                    ("LiquidAI/Small-GGUF", 4e8), ("unsloth/Zed-GGUF", 8e9)]),
                         ["unsloth/Zed-GGUF"])


class Version(unittest.TestCase):
    def latest(self, tag, image=True, days=1, previous="b13409"):
        published = (veille.NOW - veille.dt.timedelta(days=days)).isoformat()
        state = {"moteurs": {"llamacpp": {"version": previous}}} if previous else {}
        with mock.patch.object(veille, "get_json", lambda *a: {"tag_name": tag, "published_at": published}), \
                mock.patch.object(veille, "image_exists", lambda i: image), \
                mock.patch.object(veille, "LAGS", []) as lags:
            return VERSION("llamacpp", state), len(lags)

    def test_only_numbered_releases(self):
        self.assertEqual(self.latest("v1.2.0"), ("v1.2.0", 0))
        self.assertEqual(self.latest("v1.2.0", previous=None), ("v1.2.0", 0))
        for tag in ("b13692", "v1.0.0-b12359-b1b770d", "v2.0.0-rc1"):
            self.assertEqual(self.latest(tag), ("b13409", 0))

    def test_a_release_without_an_image_waits_then_says_so(self):
        self.assertEqual(self.latest("v1.3.0", image=False, previous="v1.2.0"), ("v1.2.0", 0))
        self.assertEqual(self.latest("v1.3.0", image=False, days=5, previous="v1.2.0"), ("v1.2.0", 1))
        self.assertEqual(self.latest("v1.2.0", image=False, days=60, previous="v1.2.0"), ("v1.2.0", 0))

    def test_it_reaches_the_public_file(self):
        self.assertTrue(veille.VERSION_OK.match("v1.2.0"))


class Plan(unittest.TestCase):
    def setUp(self):
        veille.version_to_measure = lambda engine, state: "v1"
        veille.discoveries = lambda state: [{"id": "hf-new", "llamacpp": "o/r:Q4_K_M"}]
        veille.LIMITS = {**veille.LIMITS, "mesures_par_nuit": 999}

    def test_four_cards_only_on_request(self):
        _, plan = veille.make_plan({})
        four = [i["cle"] for i in plan if i["config"]["id"] == "3x3060-1x3050" and not i.get("contexte")]
        named = {f"llamacpp|v1|{m['id']}|3x3060-1x3050" for m in veille.CATALOG["modeles"]
                 if "3x3060-1x3050" in m.get("configs", [])}
        self.assertEqual(set(four), named)
        self.assertIn("llamacpp|v1|qwen4-35b-a3b-q8|3x3060-1x3050", four)
        self.assertEqual({i["config"]["id"] for i in plan if i["modele"]["id"] == "hf-new"}, {"1x3060", "3x3060"})

    def test_keys_are_unique(self):
        keys = [i["cle"] for i in veille.make_plan({})[1]]
        self.assertEqual(len(keys), len(set(keys)))

    def test_a_trial_is_measured_once(self):
        state = {"mesures": {i["cle"]: "x" for i in veille.make_plan({})[1]}}
        veille.version_to_measure = lambda engine, state: "v2"
        again = [i for i in veille.make_plan(state)[1] if not i.get("contexte")]
        self.assertFalse({i["modele"]["id"] for i in again} & {"qwen4-35b-a3b-q6", "qwen38-27b-q6", "hf-new"})
        self.assertNotIn("3x3060-1x3050", {i["config"]["id"] for i in again})


class Cache(unittest.TestCase):
    NOW = 1_800_000_000

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name

    def put(self, path, days):
        p = f"{self.root}/{path}"
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write("x" * 10)
        os.utime(p, (self.NOW - days * 86400,) * 2)
        return p

    def test_cleanup(self):
        kept = [self.put("gguf/unsloth/Named/a.gguf", 90), self.put("gguf/ggml-org/Recent/a.gguf", 29),
                self.put("ollama/blobs/sha256-x", 90)]
        both = [self.put("gguf/ggml-org/Mixed/old.gguf", 90), self.put("gguf/ggml-org/Mixed/sub/new.gguf", 2)]
        old = self.put("gguf/ggml-org/Old/Q8/a.gguf", 31)
        gone, _ = banc.cleanup(self.root, {"unsloth/Named"}, 30, self.NOW)
        self.assertEqual(gone, ["ggml-org/Old"])
        self.assertFalse(os.path.exists(old))
        self.assertTrue(all(os.path.exists(p) for p in kept + both))

    def test_a_measured_one_off_leaves_the_others_in_place(self):
        q4, q8 = (self.put(f"gguf/unsloth/M/M-{q}.gguf", 1) for q in ("Q4_K_M", "Q8_0"))
        part = self.put("gguf/unsloth/M/Q8_0/M-Q8_0-00001-of-00002.gguf", 1)
        xl = self.put("gguf/unsloth/M/M-UD-Q8_K_XL.gguf", 1)
        other = self.put("gguf/unsloth/N/N-Q8_0.gguf", 1)
        gone, _ = banc.drop_measured(self.root, ["unsloth/M:Q8_0", "unsloth/Absent:Q8_0"])
        self.assertEqual(len(gone), 2)
        self.assertFalse(os.path.exists(q8) or os.path.exists(part))
        self.assertTrue(all(os.path.exists(p) for p in (q4, xl, other)))

    def test_one_offs_go_once_measured_and_no_kept_model_shares_their_file(self):
        todo, over = veille.one_offs({})
        self.assertEqual(over, [])
        self.assertEqual(len(todo), len(set(todo)))
        kept = {m["llamacpp"] for m in veille.CATALOG["modeles"] if "llamacpp" in m and not m.get("ponctuel")}
        self.assertFalse(kept & set(todo))
        for m in veille.CATALOG["modeles"]:
            if m.get("ponctuel"):
                self.assertEqual(len(m["configs"]), 1, m["id"])
        inkling = "ggml-org/Inkling-2-Mini-GGUF"
        env = lambda measured: json.loads(next(e["value"] for e in veille.cache_manifest("x", "menage", measured)
            ["spec"]["template"]["spec"]["containers"][0]["env"] if e["name"] == "BANC_PARAMS"))
        # Measured on three cards in November: still to do on four.
        before = env({"llamacpp|b1|hf-inkling-2-mini|3x3060": "x"})
        self.assertIn(inkling, before["garder"])
        self.assertEqual(before["mesures"], [])
        after = env({"llamacpp|b1|hf-inkling-2-mini|3x3060-1x3050": "x"})
        self.assertNotIn(inkling, after["garder"])
        self.assertEqual(after["mesures"], [inkling + ":Q8_0"])

    def test_cleanup_refuses_an_empty_keep_list(self):
        old = self.put("gguf/a/b/c.gguf", 90)
        with self.assertRaises(RuntimeError):
            banc.cleanup(self.root, set(), 30, self.NOW)
        self.assertTrue(os.path.exists(old))

    def test_archive_copies_named_models_once_and_stops_at_the_cap(self):
        self.put("gguf/unsloth/Named/a.gguf", 1)
        self.put("gguf/ggml-org/Other/b.gguf", 1)
        dest = f"{self.root}/nas"
        os.makedirs(dest)
        self.assertEqual(banc.archive(self.root, dest, {"unsloth/Named"}, 1), ["a.gguf"])
        self.assertEqual(banc.archive(self.root, dest, {"unsloth/Named"}, 1), [])
        self.assertFalse(os.path.exists(f"{dest}/gguf/ggml-org"))
        with self.assertRaises(RuntimeError):
            banc.archive(self.root, dest, {"ggml-org/Other"}, 15 / 1e9)

    def test_archive_takes_only_the_measured_file_of_a_one_off(self):
        for quant in ("Q4_K_M", "Q8_0"):
            self.put(f"gguf/ggml-org/M/M-{quant}.gguf", 1)
        dest = f"{self.root}/nas"
        os.makedirs(dest)
        self.assertEqual(banc.archive(self.root, dest, set(), 1, ["ggml-org/M:Q8_0"]), ["M-Q8_0.gguf"])

    def test_the_nas_goes_before_hugging_face(self):
        src = self.put("nas/gguf/o/r/M.gguf", 1)
        dest = f"{self.root}/gguf/o/r/M.gguf"
        with mock.patch.object(banc, "ARCHIVE", f"{self.root}/nas"), mock.patch.object(banc, "download") as hf:
            banc.fetch("o/r", "M.gguf", 10, dest)
            hf.assert_not_called()
            self.assertEqual(os.path.getsize(dest), 10)
            os.remove(dest)
            banc.fetch("o/r", "M.gguf", 11, dest)              # changed upstream
            self.assertEqual(hf.call_count, 1)
            with mock.patch.object(banc.shutil, "copyfile", side_effect=OSError("stale file handle")):
                banc.fetch("o/r", "M.gguf", 10, dest)
            self.assertEqual(hf.call_count, 2)
            os.remove(src)
            banc.fetch("o/r", "M.gguf", 10, dest)
            self.assertEqual(hf.call_count, 3)
        self.assertFalse(os.path.exists(dest) or os.path.exists(dest + ".nas.part"))

    def test_prefetch_mounts_the_nas_only_when_it_answers(self):
        item = {"moteur": "llamacpp", "config": veille.CATALOG["configs"][0], "image": "i",
                "modele": {"id": "m", "llamacpp": "o/r:Q8_0"}}
        def mounts(up):
            with mock.patch.object(veille, "nas_answers", return_value=up):
                spec = veille.manifest("x", item, "prefetch")["spec"]["template"]["spec"]
            return [(m["name"], m.get("readOnly")) for m in spec["containers"][0]["volumeMounts"]
                    if m["name"] == "archive"], [v for v in spec["volumes"] if v["name"] == "archive"]
        self.assertEqual(mounts(False), ([], []))
        mount, volume = mounts(True)
        self.assertEqual(mount, [("archive", True)])
        self.assertEqual(volume, [veille.nas_volume()])

    def test_nas_down_is_a_failed_archive_and_no_pod(self):
        with mock.patch.object(veille, "nas_answers", return_value=False), \
                mock.patch.object(veille, "run_job") as pod, mock.patch.object(veille, "LAGS", []) as lags:
            self.assertFalse(veille.cache_job("archive"))
            self.assertFalse(veille.cache_job("archive"))
            pod.assert_not_called()
            self.assertEqual(len(lags), 1)

    def test_no_download_without_room(self):
        with mock.patch.multiple(banc, CACHE=self.root, MIN_FREE_GB=1e9), self.assertRaisesRegex(RuntimeError, "disque plein"):
            banc.check_room(0)

    def test_manifests(self):
        self.assertIn("unsloth/Qwen4-35B-A3B-GGUF", veille.named_repos())
        self.assertNotIn("nvidia", json.dumps(veille.cache_manifest("x", "menage")).replace("NVIDIA", ""))
        model = next(m for m in veille.CATALOG["modeles"] if "llamacpp" in m)
        item = {"moteur": "llamacpp", "config": veille.CATALOG["configs"][0], "modele": model, "image": "i"}
        for m in (veille.cache_manifest("x", "menage"), veille.manifest("x", item, "mesure", "f")):
            self.assertIn(veille.CACHE_VOLUME, m["spec"]["template"]["spec"]["volumes"])
        nas = {"archive": {"serveur": "nas", "chemin": "/modeles", "max_go": 1000}}
        self.enterContext(mock.patch.dict(veille.CACHE, nas))
        spec = veille.cache_manifest("x", "archive")["spec"]["template"]["spec"]
        self.assertEqual(spec["volumes"][-1]["nfs"], {"server": "nas", "path": "/modeles"})
        self.assertTrue(spec["containers"][0]["volumeMounts"][0]["readOnly"])

    def test_minutes_of_a_model(self):
        def limits(model):
            item = {"moteur": "llamacpp", "config": veille.CATALOG["configs"][1], "modele": model, "image": "i"}
            spec = veille.manifest("x", item, "mesure", "f")["spec"]
            env = spec["template"]["spec"]["containers"][0]["env"]
            params = json.loads(next(e["value"] for e in env if e["name"] == "BANC_PARAMS"))
            return spec["activeDeadlineSeconds"], params["minutes"]
        base = {"id": "m", "llamacpp": "o/r:Q8_0"}
        usual = veille.LIMITS["minutes_par_mesure"]
        self.assertEqual(limits(base), (usual * 60, usual))
        self.assertEqual(limits({**base, "minutes": 35}), (2100, 35))

    def test_slow_model_keeps_time_for_its_demonstration(self):
        with mock.patch.dict(banc.PARAMS, {"minutes": 20}):
            left = lambda jps: banc.START + 1200 - banc.quality_end(jps)
            self.assertAlmostEqual(left(60), 300)
            self.assertAlmostEqual(left(None), 300)
            self.assertGreater(left(11.5), 4 * banc.DEMO_TOKENS / 11.5)


class Contexts(unittest.TestCase):
    ROW = {"date": "2026-12-24T05:00:12+00:00", "moteur": "llamacpp", "version": "b1", "modele": "qwen3-8b",
           "config": "1x3060", "statut": "ok", "quant": "Q4_K_M", "decode_jps": 41.5, "contexte": 32768,
           "cache_kv": "f16", "ttft_plein_s": 21.4, "jetons_prompt": 31900, "qualite": {}}

    def setUp(self):
        self.enterContext(mock.patch.object(veille, "CONTEXT_ROWS", []))
        self.enterContext(mock.patch.object(veille, "s3_write"))

    def item(self, size=32768, config="1x3060"):
        return next(i for i in veille.context_plan("b1", {}) if i["modele"]["id"] == "qwen3-8b"
                    and i["contexte"] == size and i["config"]["id"] == config)

    def test_plan_is_last_unique_and_done_once(self):
        plan = veille.context_plan("b1", {})
        self.assertEqual(len(plan), len({i["cle"] for i in plan}))
        self.assertTrue(all(i["modele"].get("reference") or i["modele"].get("contextes") for i in plan))
        four = [i for i in plan if i["config"]["id"] == "3x3060-1x3050"]
        self.assertEqual({(i["modele"]["id"], i["kv"]) for i in four}, {("qwen4-35b-a3b-q6", "q8_0")})
        self.assertEqual([i["contexte"] for i in plan[:4]], [8192, 32768, 131072, 262144])
        state = {}
        for i in plan:
            veille.record(state, [], i, {"statut": "ok"})
        self.assertEqual(veille.context_plan("b2", state), [])
        self.assertEqual(veille.context_plan(None, {}), [])
        with mock.patch.object(veille, "version_to_measure", lambda e, s: "b1"), \
                mock.patch.object(veille, "discoveries", lambda s: []), \
                mock.patch.dict(veille.LIMITS, mesures_par_nuit=999):
            kinds = [bool(i.get("contexte")) for i in veille.make_plan({})[1]]
        self.assertEqual(kinds, sorted(kinds))
        self.assertEqual(sum(kinds), len(plan))

    def test_the_usual_index_never_gets_one(self):
        state, index = {}, []
        veille.record(state, index, self.item(), {"statut": "ok", "perf": {"ttft_plein_s": 2, "decode_jps": 3}})
        self.assertEqual((index, state.get("mesures")), ([], None))
        self.assertEqual((veille.CONTEXT_ROWS[0]["contexte"], veille.CONTEXT_ROWS[0]["ttft_plein_s"]), (32768, 2))

    def test_a_run_made_again_replaces_the_old_one_unless_it_failed(self):
        def speeds():
            return [(x["statut"], x["decode_jps"]) for x in veille.CONTEXT_ROWS]
        veille.record({}, [], self.item(), {"statut": "ok", "perf": {"decode_jps": 3}})
        veille.record({}, [], self.item(8192), {"statut": "ok", "perf": {"decode_jps": 9}})
        veille.record({}, [], self.item(), {"statut": "ok", "perf": {"decode_jps": 4}})
        self.assertEqual(speeds(), [("ok", 9), ("ok", 4)])
        veille.record({}, [], self.item(), {"statut": "echec"})
        self.assertEqual(speeds(), [("ok", 9), ("ok", 4), ("echec", None)])

    def test_a_very_long_context_gets_more_time(self):
        self.assertEqual([veille.minutes_for(self.item(s)) for s in (131072, 262144)], [20, 35])

    def test_a_smaller_size_that_did_not_fit_settles_the_larger(self):
        state = {}
        veille.record(state, [], self.item(), {"statut": "ne_rentre_pas"})
        self.assertEqual(veille.smaller_did_not_fit(self.item(131072), state), 32768)
        self.assertIsNone(veille.smaller_did_not_fit(self.item(8192), state))
        self.assertIsNone(veille.smaller_did_not_fit(self.item(131072, "3x3060"), state))

    def test_what_did_not_fit_is_tried_once_in_the_smaller_precision(self):
        def left(state):
            return [(i["contexte"], i["kv"]) for i in veille.context_plan("b1", state)
                    if i["modele"]["id"] == "qwen3-8b" and i["config"]["id"] == "1x3060"]
        state = {}
        for size, status in ((8192, "ok"), (32768, "ne_rentre_pas"), (131072, "contexte_trop_grand"),
                             (262144, "contexte_trop_grand")):
            veille.record(state, [], self.item(size), {"statut": status})
        self.assertEqual(left(state), [(32768, "q8_0")])
        with mock.patch.dict(veille.CONTEXTS, kv_repli=None):
            self.assertEqual(left(state), [])
        again = next(i for i in veille.context_plan("b1", state)
                     if i["kv"] == "q8_0" and i["modele"]["id"] == "qwen3-8b")
        args = veille.manifest("x", again, "mesure", "f")["spec"]["template"]["spec"]["initContainers"][0]["args"]
        self.assertIn("-ctk q8_0 -ctv q8_0", " ".join(args))
        veille.record(state, [], again, {"statut": "ne_rentre_pas"})
        self.assertEqual(left(state), [])
        self.assertEqual(state["contextes"]["qwen3-8b|1x3060|32768|f16"]["statut"], "ne_rentre_pas")

    def test_server_arguments(self):
        spec = veille.manifest("x", self.item(), "mesure", "f")["spec"]["template"]["spec"]
        args = " ".join(spec["initContainers"][0]["args"])
        self.assertIn("-c 32768 ", args)
        self.assertIn("-np 1 --cache-ram 0 -ctk f16 -ctv f16", args)
        params = json.loads(next(e["value"] for e in spec["containers"][0]["env"] if e["name"] == "BANC_PARAMS"))
        self.assertEqual((params["contexte"], params["rempli"]), (32768, True))
        usual = {k: v for k, v in self.item().items() if k not in ("contexte", "kv")}
        args = veille.manifest("x", usual, "mesure", "f")["spec"]["template"]["spec"]["initContainers"][0]["args"]
        self.assertIn("8192", args)
        self.assertNotIn("-ctk", args)

    def test_public_rows(self):
        out = veille.public_context_row(self.ROW)
        self.assertEqual((out["contexte"], out["cache_kv"], out["ttft_plein_s"]), (32768, "f16", 21.4))
        self.assertEqual(veille.public_context_row({**self.ROW, "statut": "contexte_trop_grand"})["statut"],
                         "contexte_trop_grand")
        for bad in ({"contexte": 5}, {"contexte": None}, {"cache_kv": "<b>"}, {"modele": "<b>"}, {"statut": "x"}):
            self.assertIsNone(veille.public_context_row({**self.ROW, **bad}))

    def test_night_summary_names_the_sizes(self):
        with mock.patch.object(veille, "notify") as sent:
            veille.ntfy_summary([{**self.ROW, "contexte": 131072, "statut": "ne_rentre_pas"}, self.ROW])
        self.assertEqual(sent.call_args.args[1],
                         "qwen3-8b, contexte plein (llama.cpp b1) : 1 carte 32k 41,5 j/s ; 1 carte 128k : n'entre pas")
        with mock.patch.object(veille, "notify") as sent:
            veille.ntfy_summary([{**self.ROW, "cache_kv": "q8_0"}])
        self.assertIn("1 carte 32k (cache 8 bits) 41,5 j/s", sent.call_args.args[1])

    def fill(self, size, counted, prompt=None):
        """filled_performance() against a server of `counted` tokens a paragraph."""
        def stream(messages, max_tokens, timeout):
            n = messages[0]["content"].count(banc.LONG_TEXT) * counted
            self.assertLess(n + max_tokens, size)
            return 10.0, 12.0, prompt or n, 101, 2.0
        with mock.patch.object(banc, "CONTEXT", size), mock.patch.object(banc, "stream", stream), \
                mock.patch.object(banc, "http", lambda *a, **k: {"tokens": [0] * 10 * counted}):
            return banc.filled_performance()

    def test_the_prompt_fills_the_context(self):
        for size in veille.CONTEXTS["tailles"]:
            perf = self.fill(size, 130)
            self.assertGreater(perf["jetons_prompt"], 0.85 * size)
            self.assertEqual((perf["decode_jps"], perf["ttft_plein_s"], len(perf["passes"])), (50.0, 10.0, 3))
        with self.assertRaisesRegex(RuntimeError, "pas rempli"):
            self.fill(32768, 130, prompt=8192)

    def test_a_model_made_for_less_is_said_before_the_gpu(self):
        def answer(method, url, *a, **k):
            return tree("M-Q4_K_M.gguf") if "/tree/" in url else {"gguf": {"context_length": 40960}}
        for size, status in ((131072, "contexte_trop_grand"), (32768, "ok")):
            with mock.patch.multiple(banc, SOURCE="o/r:Q4_K_M", CONTEXT=size, http=answer), \
                    mock.patch.dict(banc.PARAMS, rempli=True), mock.patch.object(banc, "fetch"), \
                    mock.patch.object(banc, "check_room"), mock.patch.object(banc, "result") as result:
                banc.prefetch()
            self.assertEqual(result.call_args.kwargs["statut"], status)

    def night(self, plan, answers):
        """main() with every machine replaced; `answers`: run_job's results."""
        calls = []

        def job(item, mode, file=None):
            calls.append((mode, item["contexte"]))
            return dict(answers[mode, item["contexte"]])
        with mock.patch.multiple(veille, make_plan=lambda s: ({"llamacpp": "b1"}, plan), run_job=job,
                                 s3_read=lambda key, default: default, cache_job=lambda *a: True,
                                 wait_for_lease=mock.DEFAULT, ssh_bob=mock.DEFAULT,
                                 kuma_monitor=lambda pause: True, publish=mock.DEFAULT, notify=mock.DEFAULT) as m:
            m["publish"].return_value = True
            return veille.main(), calls, m

    def test_a_night(self):
        fits = {"statut": "ok", "fichier": "f", "quant": "Q4_K_M", "taille_go": 5}
        plan = [self.item(s) for s in (8192, 32768, 131072)]
        code, calls, m = self.night(plan, {
            ("prefetch", 8192): fits, ("prefetch", 32768): fits, ("prefetch", 131072): fits,
            ("mesure", 8192): {"statut": "ok", "perf": {"decode_jps": 50}}, ("mesure", 32768): {"statut": "ne_rentre_pas"}})
        self.assertEqual(code, 0)
        self.assertEqual([c for c in calls if c[0] == "mesure"], [("mesure", 8192), ("mesure", 32768)])
        self.assertEqual([r["statut"] for r in veille.CONTEXT_ROWS], ["ok", "ne_rentre_pas", "ne_rentre_pas"])
        self.assertEqual([c.args[0] for c in m["ssh_bob"].call_args_list], ["pause", "reprise"])

    def test_answers_known_at_download_time_leave_bob_alone(self):
        code, _, m = self.night([self.item(131072)], {("prefetch", 131072): {"statut": "contexte_trop_grand"}})
        self.assertEqual(code, 0)
        m["ssh_bob"].assert_not_called()
        m["publish"].assert_called_once()


if __name__ == "__main__":
    unittest.main()
