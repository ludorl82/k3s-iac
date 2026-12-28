"""Offline tests of the bench: which file it measures, and which quantization
it publishes. Standard library only."""
import contextlib
import io
import json
import os
import struct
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

    VRAM = {"pic_mio": {"0": 5411, "1": 5923, "2": 14, "3": 6649},
            "total_mio": {"0": 12288, "1": 12288, "2": 8192, "3": 12288}}

    def test_the_split_names_the_cards_of_the_set_only(self):
        split = veille.card_split({"id": "3x3060", "cartes": "0,1,3"}, self.VRAM)
        self.assertEqual(split, [[5411, 12288], [5923, 12288], [6649, 12288]])
        self.assertEqual(veille.card_split({"cartes": "0"}, self.VRAM), [[5411, 12288]])
        for config, vram in (({"cartes": "0,7"}, self.VRAM), ({"cartes": "0"}, None), ("3x3060", self.VRAM),
                             ({}, self.VRAM), ({"cartes": "0"}, {"pic_mio": {"0": 1.5}, "total_mio": {"0": 12288}})):
            self.assertIsNone(veille.card_split(config, vram))

    def test_the_server_sees_its_set_through_cuda(self):
        item = {"moteur": "llamacpp", "image": "i", "config": {"id": "2x3060", "cartes": "GPU-a,GPU-c"},
                "modele": {"id": "m", "llamacpp": "o/r:Q4_K_M"}}
        server = veille.manifest("j", item, "mesure", "m.gguf")["spec"]["template"]["spec"]["initContainers"][0]
        env = {e["name"]: e["value"] for e in server["env"]}
        self.assertEqual((env["NVIDIA_VISIBLE_DEVICES"], env["CUDA_VISIBLE_DEVICES"]), ("all", "GPU-a,GPU-c"))

    def test_cards_named_by_uuid_are_found_at_any_index(self):
        vram = {**self.VRAM, "uuid": {"0": "GPU-a", "1": "GPU-b", "2": "GPU-x", "3": "GPU-c"}}
        self.assertEqual(veille.card_split({"cartes": "GPU-a,GPU-b,GPU-c"}, vram),
                         [[5411, 12288], [5923, 12288], [6649, 12288]])
        self.assertIsNone(veille.card_split({"cartes": "GPU-a,GPU-gone"}, vram))

    def test_all_is_every_card_sampled(self):
        vram = {"pic_mio": {"2": 6649, "0": 5411, "1": 5923}, "total_mio": {"0": 12288, "1": 12288, "2": 12288}}
        self.assertEqual(veille.card_split({"id": "3x3060", "cartes": "all"}, vram),
                         [[5411, 12288], [5923, 12288], [6649, 12288]])
        self.assertIsNone(veille.card_split({"cartes": "all"}, {**vram, "total_mio": {"0": 12288}}))
        self.assertIsNone(veille.card_split({"cartes": "all"}, {}))

    def test_the_split_reaches_the_public_file_only_whole(self):
        row = {"date": "2026-12-22T05:00:12+00:00", "moteur": "llamacpp", "version": "b13409",
               "modele": "qwen38-27b", "config": "3x3060", "statut": "ok"}
        good = [[5411, 12288], [5923, 12288], [6649, 12288]]
        self.assertEqual(veille.public_row({**row, "vram_cartes_mio": good})["vram_cartes_mio"], good)
        for bad in (None, good[:2], good + [[1, 12288]], [[5411, 12288], [5923, 12288], [13000, 12288]],
                    [[5411, 12288], [5923, 12288], [6649.5, 12288]], [[5411, 12288], [5923, 12288], [True, 12288]],
                    [[5411, 12288], [5923, 12288], "<b>"], [[5411, 12288], [5923, 12288], [-1, 12288]],
                    [[5411, 12288], [5923, 12288], [5, 5]]):
            self.assertNotIn("vram_cartes_mio", veille.public_row({**row, "vram_cartes_mio": bad}))
        self.assertNotIn("vram_cartes_mio",
                         veille.public_row({**row, "statut": "ne_rentre_pas", "vram_cartes_mio": good}))

    def test_older_rows_get_their_split_once(self):
        full = {"config": {"id": "3x3060", "cartes": "0,1,3"}, "vram": self.VRAM}
        rows = [{"moteur": "llamacpp", "statut": "ok", "fichier": "resultats/a.json"},
                {"moteur": "llamacpp", "statut": "ne_rentre_pas", "fichier": "resultats/b.json"},
                {"moteur": "ollama", "statut": "ok", "fichier": "resultats/c.json"},
                {"moteur": "llamacpp", "statut": "ok", "fichier": "resultats/d.json",
                 "vram_cartes_mio": [[1, 12288]]}]
        with mock.patch.object(veille, "s3_read", return_value=full) as read:
            self.assertTrue(veille.backfill_cards(rows))
            self.assertFalse(veille.backfill_cards(rows))
        read.assert_called_once_with("resultats/a.json", {})
        self.assertEqual(rows[0]["vram_cartes_mio"], [[5411, 12288], [5923, 12288], [6649, 12288]])
        self.assertNotIn("vram_cartes_mio", rows[1])
        with mock.patch.object(veille, "s3_read", return_value=full), \
                mock.patch.object(veille, "s3_write") as written, mock.patch.object(veille, "CONTEXT_ROWS", []):
            self.assertTrue(veille.catch_up([{"moteur": "llamacpp", "statut": "ok", "fichier": "resultats/f.json"}]))
            self.assertFalse(veille.catch_up(rows))
        self.assertEqual([c.args[0] for c in written.call_args_list], ["index.json"])
        with mock.patch.object(veille, "s3_read", side_effect=RuntimeError("s3")):
            late = [{"moteur": "llamacpp", "statut": "ok", "fichier": "resultats/e.json"}]
            self.assertFalse(veille.backfill_cards(late))
        self.assertNotIn("vram_cartes_mio", late[0])

    def test_a_row_left_without_a_split_is_tried_again(self):
        rows = [{"moteur": "llamacpp", "statut": "ok", "fichier": "resultats/a.json"}]
        with mock.patch.object(veille, "s3_read", return_value={"config": {"cartes": "0,7"}, "vram": self.VRAM}):
            self.assertTrue(veille.backfill_cards(rows))
            self.assertIsNone(rows[0]["vram_cartes_mio"])
            self.assertFalse(veille.backfill_cards(rows))        # nothing new: nothing written
        with mock.patch.object(veille, "s3_read", return_value={"config": {"cartes": "0"}, "vram": self.VRAM}):
            self.assertTrue(veille.backfill_cards(rows))
        self.assertEqual(rows[0]["vram_cartes_mio"], [[5411, 12288]])


class OfficialNames(unittest.TestCase):
    ROW = {"date": "2026-12-22T05:00:12+00:00", "moteur": "llamacpp", "version": "b13409",
           "config": "3x3060", "statut": "ok"}

    def names(self, index, bucket, hf, created=None):
        """model_names over a fake bucket and a fake Hugging Face: (names, what was written, lags).
        `created`: {repo: createdAt, or an error}; without it the release days are left out."""
        written = {}
        asked = self.asked = []

        def answer(url):
            repo = veille.urllib.parse.unquote(url.split("/api/models/")[1].split("?")[0])
            if "createdAt" in url:
                asked.append(repo)
                if isinstance(created.get(repo), Exception) or repo not in created:
                    raise created.get(repo) or veille.urllib.error.HTTPError(url, 404, "gone", {}, None)
                return {"createdAt": created[repo]}
            if isinstance(hf.get(repo), Exception) or repo not in hf:
                raise hf.get(repo) or veille.urllib.error.HTTPError(url, 404, "gone", {}, None)
            return {"baseModels": {"models": [{"id": b} for b in hf[repo]]}}
        with mock.patch.object(veille, "s3_read", lambda key, default: bucket.get(key, default)), \
                mock.patch.object(veille, "s3_write", written.__setitem__), \
                mock.patch.object(veille, "get_json", answer), \
                mock.patch.object(veille, "CONTEXT_ROWS", []), \
                mock.patch.object(veille.time, "sleep", lambda s: None), \
                mock.patch.object(veille, "release_days", veille.release_days if created is not None else lambda *a: None), \
                mock.patch.object(veille, "LAGS", []) as lags:
            return veille.model_names(index), written, list(lags)

    def test_the_name_is_the_one_of_the_model_the_gguf_was_made_from(self):
        index = [{**self.ROW, "modele": "qwen38-27b"}]
        names, written, lags = self.names(index, {}, {"unsloth/Qwen3.8-27B-GGUF": ["Qwen/Qwen3.8-27B"]})
        self.assertEqual(names, {"qwen38-27b": {"nom": "Qwen3.8-27B", "depot": "Qwen/Qwen3.8-27B"}})
        self.assertEqual(written, {"modeles.json": names})
        self.assertEqual(lags, [])

    def test_a_repo_of_the_author_keeps_its_own_name(self):
        with mock.patch.object(veille, "get_json", lambda url: {}):
            self.assertEqual(veille.official("ibm-granite/granite-4.2-8b-GGUF"),
                             {"nom": "granite-4.2-8b", "depot": "ibm-granite/granite-4.2-8b-GGUF"})

    def test_a_discovered_model_is_found_through_its_result(self):
        index = [{**self.ROW, "modele": "hf-flint", "fichier": "resultats/x.json"}]
        bucket = {"resultats/x.json": {"modele": {"id": "hf-flint", "llamacpp": "ggml-org/Flint-GGUF:Q4_K_M"}}}
        names, _, _ = self.names(index, bucket, {"ggml-org/Flint-GGUF": ["acme/Flint"]})
        self.assertEqual(names["hf-flint"], {"nom": "Flint", "depot": "acme/Flint"})
        self.assertEqual(veille.public_names(names), {"flint": {"nom": "Flint", "depot": "acme/Flint"}})

    def test_a_known_name_is_not_asked_again(self):
        index = [{**self.ROW, "modele": "qwen38-27b"}]
        known = {"qwen38-27b": {"nom": "Qwen3.8-27B", "depot": "Qwen/Qwen3.8-27B"}}
        names, written, lags = self.names(index, {"modeles.json": dict(known)}, {})
        self.assertEqual((names, written, lags), (known, {}, []))

    def test_an_unreadable_name_waits_for_the_next_night(self):
        index = [{**self.ROW, "modele": "qwen38-27b"}]
        names, written, lags = self.names(index, {}, {"unsloth/Qwen3.8-27B-GGUF": OSError("timeout")})
        self.assertEqual((names, written), ({}, {}))
        self.assertEqual(lags, ["nom officiel de qwen38-27b illisible"])
        # A repo that is gone will not come back: no red night for it.
        self.assertEqual(self.names(index, {}, {})[2], [])

    def test_a_rate_limit_ends_the_asking_for_tonight(self):
        index = [{**self.ROW, "modele": m} for m in ("gemma3-12b", "qwen38-27b")]
        limit = veille.urllib.error.HTTPError("u", 429, "slow down", {}, None)
        names, _, lags = self.names(index, {}, {"unsloth/gemma-3-12b-it-GGUF": limit,
                                                "unsloth/Qwen3.8-27B-GGUF": ["Qwen/Qwen3.8-27B"]})
        self.assertEqual((names, lags), ({}, []))

    def test_the_catalogue_may_name_a_model_itself(self):
        index = [{**self.ROW, "modele": "qwen38-27b"}]
        model = next(m for m in veille.CATALOG["modeles"] if m["id"] == "qwen38-27b")
        with mock.patch.dict(model, nom="Qwen 3.8 27B"):
            names, _, _ = self.names(index, {}, {"unsloth/Qwen3.8-27B-GGUF": ["Qwen/Qwen3.8-27B"]})
        self.assertEqual(names["qwen38-27b"], {"nom": "Qwen 3.8 27B", "depot": "Qwen/Qwen3.8-27B"})

    def test_only_what_looks_like_a_name_is_published(self):
        known = {"a": {"nom": "<script>", "depot": "o/r"}, "b": {"nom": "Good-1.5", "depot": "not a repo"},
                 "c": "x", "hf-d": {"nom": "D 2", "depot": "o/D-2"}, "E": {"nom": "E"}}
        self.assertEqual(veille.public_names(known), {"b": {"nom": "Good-1.5"}, "d": {"nom": "D 2", "depot": "o/D-2"}})

    QWEN = {"nom": "Qwen3.8-27B", "depot": "Qwen/Qwen3.8-27B"}

    def test_a_new_model_gets_the_day_its_authors_repo_was_created(self):
        index = [{**self.ROW, "modele": "qwen38-27b"}]
        names, written, lags = self.names(index, {}, {"unsloth/Qwen3.8-27B-GGUF": ["Qwen/Qwen3.8-27B"]},
                                          {"Qwen/Qwen3.8-27B": "2026-08-05T08:22:59.000Z"})
        self.assertEqual(names, {"qwen38-27b": {**self.QWEN, "sortie": "2026-08-05"}})
        self.assertEqual((written, lags), ({"modeles.json": names}, []))
        self.assertEqual(veille.public_names(names), names)

    def test_a_model_named_before_the_field_gets_its_day_once_for_all_its_quantizations(self):
        index = [{**self.ROW, "modele": m} for m in ("qwen38-27b", "qwen38-27b-q8")]
        known = {"qwen38-27b": dict(self.QWEN), "qwen38-27b-q8": dict(self.QWEN), "gone": dict(self.QWEN)}
        names, written, _ = self.names(index, {"modeles.json": known}, {}, {"Qwen/Qwen3.8-27B": "2026-08-05T08:22:59.000Z"})
        self.assertEqual([names[m].get("sortie") for m in sorted(names)], [None, "2026-08-05", "2026-08-05"])
        self.assertNotIn("sortie", names["gone"])                # no longer published: not asked
        self.assertEqual((self.asked, list(written)), (["Qwen/Qwen3.8-27B"], ["modeles.json"]))
        # Known now: nothing asked, nothing written.
        self.assertEqual(self.names(index, {"modeles.json": names}, {}, {})[1], {})
        self.assertEqual(self.asked, [])

    def test_a_day_that_cannot_be_read_waits_and_a_repo_that_is_gone_does_not(self):
        index = [{**self.ROW, "modele": "qwen38-27b"}]
        bucket = lambda: {"modeles.json": {"qwen38-27b": dict(self.QWEN)}}      # noqa: E731
        names, written, lags = self.names(index, bucket(), {}, {"Qwen/Qwen3.8-27B": OSError("timeout")})
        self.assertEqual((names, written, lags), ({"qwen38-27b": self.QWEN}, {}, ["date de sortie de qwen38-27b illisible"]))
        limit = veille.urllib.error.HTTPError("u", 429, "slow down", {}, None)
        self.assertEqual(self.names(index, bucket(), {}, {"Qwen/Qwen3.8-27B": limit}), ({"qwen38-27b": self.QWEN}, {}, []))
        names, _, lags = self.names(index, bucket(), {}, {})
        self.assertEqual((names, lags), ({"qwen38-27b": {**self.QWEN, "sortie": None}}, []))
        self.assertEqual(veille.public_names(names), {"qwen38-27b": self.QWEN})

    def test_only_what_looks_like_a_day_is_published(self):
        for day in ("2026-08-05T08:22", "<script>", 20260805, None):
            self.assertEqual(veille.public_names({"a": {**self.QWEN, "sortie": day}}), {"a": self.QWEN})


class Discovery(unittest.TestCase):
    def find(self, repos, state=None):
        """repos: (id, parameters) or (id, parameters, more fields)."""
        def answer(url, *a, **k):
            author = url.split("author=")[1].split("&")[0]
            # Hugging Face only returns the fields asked for.
            self.assertIn("expand%5B%5D=tags", url)
            return [{"id": r, "createdAt": veille.NOW.isoformat(), "downloads": 10**6,
                     "gguf": {"total": params}, **(more[0] if more else {})} for r, params, *more in repos if r.startswith(author + "/")]
        with mock.patch.object(veille, "get_json", answer), \
                mock.patch.object(banc, "weigh", lambda *a: (5e9, 0)):
            return [m["decouvert"] for m in DISCOVERIES(state or {})]

    def test_a_measured_id_does_not_take_the_place(self):
        state = {"mesures": {"llamacpp|v1|hf-a-model|3x3060": "x"}}
        self.assertEqual(self.find([("unsloth/A-Model-GGUF", 8e9), ("unsloth/B-Model-GGUF", 8e9)], state),
                         ["unsloth/B-Model-GGUF"])

    def test_a_catalogue_model_is_not_discovered(self):
        self.assertEqual(self.find([("google/gemma-4-12B-it-qat-q4_0-gguf", 12e9),
                                    ("ggml-org/Qwen4-35B-A3B-GGUF", 56e9),
                                    ("unsloth/Zed-GGUF", 8e9)]), ["unsloth/Zed-GGUF"])

    def test_drafts_and_tiny_models_are_left_out(self):
        self.assertEqual(self.find([("openbmb/A-15B-DSpark-GGUF", 8e9), ("openbmb/A-15B-mtp-GGUF", 8e9),
                                    ("LiquidAI/Small-GGUF", 4e8), ("unsloth/Zed-GGUF", 8e9)]),
                         ["unsloth/Zed-GGUF"])


    def test_a_decision_model_is_left_out(self):
        """Clef-2 is filed under image-text-to-text; only its tags tell."""
        chat = {"pipeline_tag": "image-text-to-text", "tags": ["gguf", "conversational"]}
        decision = {**chat, "tags": ["gguf", "decision-model", "conversational"]}
        self.assertEqual(self.find([("ggml-org/Clef-2-GGUF", 33e9, decision), ("unsloth/Zed-GGUF", 8e9, chat)]),
                         ["unsloth/Zed-GGUF"])

    def test_the_table_does_not_count_against_the_cards(self):
        """Hugging Face says 56 G parameters for Qwen4-35B, table included."""
        self.assertEqual(self.find([("unsloth/Big-GGUF", 56.4e9)]), ["unsloth/Big-GGUF"])


class Placement(unittest.TestCase):
    def place(self, **weights):
        """weights: quant → (GB on the cards, GB of table)."""
        def weigh(repo, quant, limit):
            w = weights.get(quant)
            if isinstance(w, Exception):
                raise w
            return w and tuple(x * 1e9 for x in w)
        with mock.patch.object(banc, "weigh", weigh), mock.patch.object(veille, "LAGS", []) as lags:
            return veille.placement("o/r"), len(lags)

    def plan(self, place):
        model = {"id": "hf-x", "decouvert": "o/r", **place}
        with mock.patch.object(veille, "version_to_measure", lambda e, s: "v1"), \
                mock.patch.object(veille, "discoveries", lambda s: [model]), \
                mock.patch.dict(veille.LIMITS, mesures_par_nuit=999):
            return [i for i in veille.make_plan({})[1] if i["modele"]["id"] == "hf-x"]

    def test_a_table_goes_in_ram_and_only_the_rest_counts_on_the_cards(self):
        place, _ = self.place(Q4_K_M=None, Q8_0=(30.5, 21.8))
        self.assertEqual(place["llamacpp"], "o/r:Q8_0")
        self.assertGreater(place["taille_max_go"], 50)
        item = self.plan(place)[-1]
        self.assertEqual(item["config"]["cartes"].count("GPU-"), 3)
        pod = veille.manifest("x", item, "mesure", "f")["spec"]["template"]["spec"]
        self.assertIn("-ot per_layer_token_embd=CPU", " ".join(pod["initContainers"][0]["args"]))

    def test_more_than_the_three_3060_hold_is_not_measured(self):
        # qwen4 in Q8: 38.2 GB on the cards. Bob's other cards are never used.
        self.assertEqual(self.place(Q4_K_M=None, Q8_0=(38.2, 21.8)), (None, 0))

    def test_up_to_three_cards_nothing_changes(self):
        for cards in (5, 24.7, 34):
            place, _ = self.place(Q4_K_M=(cards, 0))
            self.assertNotIn("args_llamacpp", place)
            self.assertEqual([i["config"]["id"] for i in self.plan(place)], ["1x3060", "2x3060", "3x3060"])

    def test_the_first_quantization_that_fits(self):
        self.assertEqual(self.place(Q4_K_M=(20, 0), Q8_0=(35, 0))[0]["llamacpp"], "o/r:Q4_K_M")
        self.assertEqual(self.place(Q4_K_M=(20, 41), Q8_0=(33, 22))[0]["llamacpp"], "o/r:Q8_0")

    def test_what_does_not_fit(self):
        self.assertEqual(self.place(Q4_K_M=(40.1, 0), Q8_0=(80, 0)), (None, 0))
        self.assertEqual(self.place(Q4_K_M=(20, 30.1)), (None, 0))
        self.assertEqual(self.place(), (None, 0))

    def test_an_unreadable_weight_is_said_a_closed_repo_is_not(self):
        closed = veille.urllib.error.HTTPError("u", 401, "gated", {}, None)
        self.addCleanup(closed.close)
        self.assertEqual(self.place(Q4_K_M=closed), (None, 0))
        self.assertEqual(self.place(Q4_K_M=ValueError("x")), (None, 1))
        self.assertEqual(self.place(Q4_K_M=OSError("x")), (None, 1))

    def test_one_that_does_not_fit_does_not_take_the_place(self):
        repos = [{"id": f"unsloth/{n}-GGUF", "createdAt": veille.NOW.isoformat(), "downloads": 10**6,
                  "gguf": {"total": 9e9}} for n in ("A", "B")]
        with mock.patch.object(veille, "get_json", lambda url: repos if "author=unsloth" in url else []), \
                mock.patch.object(banc, "weigh", lambda repo, *a: (9e10 if "/A" in repo else 5e9, 0)):
            self.assertEqual([m["decouvert"] for m in DISCOVERIES({})], ["unsloth/B-GGUF"])


def gguf(*tensors):
    """A GGUF header with every kind of value: (name, offset) per tensor."""
    text = lambda s: struct.pack("<Q", len(s.encode())) + s.encode()
    keys = [text("a") + struct.pack("<II", 4, 7), text("b") + struct.pack("<I", 8) + text("é"),
            text("c") + struct.pack("<IIQ", 9, 8, 2) + text("x") + text("yy"),
            text("d") + struct.pack("<IIQ", 9, 5, 3) + bytes(12), text("e") + struct.pack("<I?", 7, True)]
    return (b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(keys)) + b"".join(keys)
            + b"".join(text(n) + struct.pack("<IQQIQ", 2, 8, 8, 0, o) for n, o in tensors))


class Weight(unittest.TestCase):
    TABLE = "per_layer_token_embd.weight"

    def test_the_table_is_found_wherever_it_is(self):
        read = lambda *t: banc.table_bytes(io.BytesIO(gguf(*t)), 1000)
        self.assertEqual(read((self.TABLE, 0)), 1000)
        self.assertEqual(read(("token_embd.weight", 0), (self.TABLE, 100), ("blk.0.x.weight", 700)), 600)
        self.assertEqual(read(("blk.1.x.weight", 700), (self.TABLE, 100), ("token_embd.weight", 0)), 600)
        self.assertEqual(read(("token_embd.weight", 0), ("blk.0.per_layer_token_embd.weight", 9)), 0)

    def test_a_broken_header_is_an_error(self):
        for bad in (b"", b"<html>", gguf((self.TABLE, 0))[:-5]):
            with self.assertRaises(ValueError):
                banc.table_bytes(io.BytesIO(bad), 1000)

    def test_a_split_model(self):
        files = {"M-Q8_0-00001-of-00002.gguf": gguf(("token_embd.weight", 0)),
                 "M-Q8_0-00002-of-00002.gguf": gguf((self.TABLE, 0))}
        sizes = [{"type": "file", "path": p, "size": s} for p, s in zip(files, (3000, 2000))]
        opened = mock.Mock(side_effect=lambda url, timeout: io.BytesIO(files[url.split("/")[-1]]))
        with mock.patch.object(banc, "http", lambda *a, **k: sizes), \
                mock.patch.object(banc.urllib.request, "urlopen", opened):
            self.assertEqual(banc.weigh("o/r", "Q8_0", 5000), (3000, 2000))
            self.assertIsNone(banc.weigh("o/r", "Q4_K_M", 5000))
            opened.reset_mock()
            self.assertEqual(banc.weigh("o/r", "Q8_0", 4999), (5000, 0))
            opened.assert_not_called()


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

    def test_only_the_three_3060_are_measured(self):
        # Ludo, 2026-12-24: the results are those of one kind of card.
        _, plan = veille.make_plan({})
        self.assertEqual({i["config"]["id"] for i in plan}, {"1x3060", "2x3060", "3x3060"})
        a, b, c = ("GPU-20fad635-d913-60f3-86e0-91f2f64f7536",
                   "GPU-e6806286-fe9e-40fa-2439-7055218afde5",
                   "GPU-36aacd7e-8aea-2eec-fe9b-17fc2f6be1a0")
        self.assertEqual({x["cartes"] for x in veille.CATALOG["configs"]}, {a, f"{a},{c}", f"{a},{b},{c}"})
        for m in veille.CATALOG["modeles"]:
            self.assertLessEqual(set(m.get("configs", [])), {"1x3060", "2x3060", "3x3060"}, m["id"])
        self.assertEqual({i["config"]["id"] for i in plan if i["modele"]["id"] == "hf-new"}, {"1x3060", "2x3060", "3x3060"})

    def test_keys_are_unique(self):
        keys = [i["cle"] for i in veille.make_plan({})[1]]
        self.assertEqual(len(keys), len(set(keys)))

    def test_a_trial_is_measured_once(self):
        state = {"mesures": {i["cle"]: "x" for i in veille.make_plan({})[1]}}
        veille.version_to_measure = lambda engine, state: "v2"
        again = [i for i in veille.make_plan(state)[1] if not i.get("contexte")]
        self.assertFalse({i["modele"]["id"] for i in again} & {"qwen4-35b-a3b-q6", "qwen38-27b-q6", "hf-new"})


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
        kept_repos = {m["llamacpp"].split(":")[0] for m in veille.CATALOG["modeles"] if not m.get("ponctuel")}
        one = next(m for m in veille.CATALOG["modeles"]
                   if m.get("ponctuel") and m["llamacpp"].split(":")[0] not in kept_repos)
        repo = one["llamacpp"].split(":")[0]
        env = lambda measured: json.loads(next(e["value"] for e in veille.cache_manifest("x", "menage", measured)
            ["spec"]["template"]["spec"]["containers"][0]["env"] if e["name"] == "BANC_PARAMS"))
        # Not measured yet on its cards: kept. Measured: its file goes.
        before = env({})
        self.assertIn(repo, before["garder"])
        self.assertEqual(before["mesures"], [])
        after = env({f"llamacpp|b1|{one['id']}|{one['configs'][0]}": "x"})
        self.assertNotIn(repo, after["garder"])
        self.assertEqual(after["mesures"], [one["llamacpp"]])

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

    def test_downloads_are_capped_and_measurements_are_not(self):
        item = {"moteur": "llamacpp", "config": veille.CATALOG["configs"][0], "image": "i",
                "modele": {"id": "m", "llamacpp": "o/r:Q8_0"}}
        def notes(mode):
            with mock.patch.object(veille, "nas_answers", return_value=False):
                return veille.manifest("x", item, mode, "f")["spec"]["template"]["metadata"]["annotations"]
        self.assertRegex(notes("prefetch")["kubernetes.io/ingress-bandwidth"], r"^\d+M$")
        self.assertEqual(notes("mesure"), {})
        self.assertEqual(veille.download_limit({"debit_max": None}), {})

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
        self.assertEqual({i["config"]["id"] for i in plan}, {"1x3060", "2x3060", "3x3060"})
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
