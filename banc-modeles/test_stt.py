"""Offline tests of the two speech benches: the scoring of stt.py and the
catalogues (stdlib only)."""
import datetime as dt
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stt  # noqa: E402
import veille_voix  # noqa: E402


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
        job = veille_voix.manifest(new, "cv-qc-v1", "vega", self.NOW)
        box = job["spec"]["template"]["spec"]["containers"][0]
        env = {e["name"]: e["value"] for e in box["env"]}
        self.assertEqual(json.loads(env["VOIX_MODELE"])["depot"], "acme/Parole-1")
        self.assertEqual((env["VOIX_JEU"], box["command"][-1]), ("cv-qc-v1", "/banc/stt.py"))
        self.assertRegex(job["metadata"]["name"], r"^[a-z0-9-]{1,50}$")
        self.assertNotIn("@", json.dumps(job))

    def test_a_result_line(self):
        self.assertEqual(veille_voix.line({"modele": "m", "statut": "ok", "wer": 0.0696, "delai_median_s": 0.077,
                                           "vram_pic_mio": 1286}), "m : 7,0 % d'erreur, 0,077 s par phrase, 1,3 Go")


if __name__ == "__main__":
    unittest.main()
