"""Offline tests of the bench: which file it measures, and which quantization
it publishes. Standard library only."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

os.environ.update(BANC_MOTEUR="ollama", BANC_SOURCE="qwen3:8b", BANC_URL="http://x")
import banc  # noqa: E402
import veille  # noqa: E402

DISCOVERIES = veille.discoveries  # some tests replace it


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
    def test_ollama_quantization_is_recorded(self):
        banc.wait_for_server = lambda t: 0
        self.enterContext(mock.patch.object(banc, "CACHE", "/"))
        banc.http = lambda m, url, *a, **k: {"models": [
            {"name": "qwen3:8b", "size": 5e9, "details": {"quantization_level": "Q4_K_M"}}]}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            banc.prefetch()
        line = [x for x in out.getvalue().splitlines() if x.startswith("BANC-RESULTAT ")][0]
        self.assertEqual(json.loads(line[14:])["quant"], "Q4_K_M")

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


class Plan(unittest.TestCase):
    def setUp(self):
        veille.version_to_measure = lambda engine, state: "v1"
        veille.discoveries = lambda state: [{"id": "hf-new", "llamacpp": "o/r:Q4_K_M"}]
        veille.LIMITS = {**veille.LIMITS, "mesures_par_nuit": 999}

    def test_four_cards_only_on_request(self):
        _, plan = veille.make_plan({})
        four = [i["cle"] for i in plan if i["config"]["id"] == "3x3060-1x3050"]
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
        again = {i["modele"]["id"] for i in veille.make_plan(state)[1]}
        self.assertFalse(again & {"qwen4-35b-a3b-q6", "qwen38-27b-q6", "hf-new"})
        self.assertNotIn("3x3060-1x3050", {i["config"]["id"] for i in veille.make_plan(state)[1]})


class Relief(unittest.TestCase):
    def start(self, answers):
        with mock.patch.object(veille, "k8s", side_effect=answers) as api, \
                mock.patch.object(veille.time, "sleep"):
            return veille.start_relief(), api

    def test_it_waits_until_the_relief_model_answers(self):
        up, api = self.start([{}, {"status": {}}, {"status": {"readyReplicas": 1}}])
        self.assertTrue(up)
        method, path, body = api.call_args_list[0].args
        self.assertEqual((method, path.rsplit("/", 1)[1], body["spec"]), ("PUT", "scale", {"replicas": 1}))

    def test_a_refusal_does_not_stop_the_bench(self):
        self.assertFalse(self.start([OSError("403")])[0])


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
                "modele": {"id": "m", "llamacpp": "o/r:Q8_0", "ollama": "m:1b"}}
        def mounts(engine, up):
            with mock.patch.object(veille, "nas_answers", return_value=up):
                spec = veille.manifest("x", {**item, "moteur": engine}, "prefetch")["spec"]["template"]["spec"]
            return [(m["name"], m.get("readOnly")) for m in spec["containers"][0]["volumeMounts"]
                    if m["name"] == "archive"], [v for v in spec["volumes"] if v["name"] == "archive"]
        self.assertEqual(mounts("llamacpp", False), ([], []))
        self.assertEqual(mounts("ollama", True), ([], []))
        mount, volume = mounts("llamacpp", True)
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


if __name__ == "__main__":
    unittest.main()
