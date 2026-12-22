"""Offline tests of the bench: which file it measures, and which quantization
it publishes. Standard library only."""
import contextlib
import io
import json
import os
import unittest

os.environ.update(BANC_MOTEUR="ollama", BANC_SOURCE="qwen3:8b", BANC_URL="http://x")
import banc  # noqa: E402
import veille  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
