"""Offline tests: no card, no model, no Wyoming."""
import os
import tempfile
import unittest
from unittest import mock

import stt_preparer
import stt_serveur


class SpeechSpan(unittest.TestCase):
    def test_silence_is_not_transcribed(self):
        self.assertIsNone(stt_serveur.speech_span([0.05] * 100, 0.032, 3.2))

    def test_a_click_is_not_speech(self):
        self.assertIsNone(stt_serveur.speech_span([0.1] * 50 + [0.9] * 3 + [0.1] * 50, 0.032, 3.3))

    def test_a_lone_yes_is_speech(self):
        self.assertIsNotNone(stt_serveur.speech_span([0.9] * 6, 0.032, 0.32))

    def test_the_speech_is_kept_with_its_margin(self):
        start, end = stt_serveur.speech_span([0.0] * 50 + [0.9] * 20 + [0.0] * 50, 0.032, 3.84)
        self.assertAlmostEqual(start, 50 * 0.032 - stt_serveur.MARGIN_S)
        self.assertAlmostEqual(end, 70 * 0.032 + stt_serveur.MARGIN_S)

    def test_the_margin_stays_inside_the_sound(self):
        self.assertEqual(stt_serveur.speech_span([0.9] * 20, 0.032, 0.64), (0.0, 0.64))


class Words(unittest.TestCase):
    def test_language(self):
        self.assertEqual(stt_serveur.language("fr-CA"), "fr")
        self.assertEqual(stt_serveur.language("en_US"), "en")
        self.assertEqual(stt_serveur.language(None), "fr")
        self.assertEqual(stt_serveur.language("sv-SE"), "fr")

    def test_punctuation_alone_is_nothing(self):
        self.assertEqual(stt_serveur.clean(" ... "), "")
        self.assertEqual(stt_serveur.clean(" Oui. "), "Oui.")


class Preparer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cache, self.nas = f"{self.tmp.name}/cache", f"{self.tmp.name}/nas"
        os.makedirs(self.cache)
        for name, value in (("CACHE", self.cache), ("NAS", self.nas)):
            patcher = mock.patch.object(stt_preparer, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def archive(self, complete=True):
        unit = f"{self.nas}/voix/hf/hub/models--{stt_preparer.REPO.replace('/', '--')}"
        os.makedirs(f"{unit}/snapshots/{stt_preparer.REVISION}")
        with open(f"{unit}/snapshots/{stt_preparer.REVISION}/model.safetensors", "w") as f:
            f.write("weights")
        if complete:
            open(f"{unit}/.complet", "w").close()

    def run_preparer(self):
        with mock.patch.object(stt_preparer, "download", side_effect=lambda d: os.makedirs(d)) as download:
            stt_preparer.main()
        return download.called

    def test_the_nas_first(self):
        self.archive()
        self.assertFalse(self.run_preparer())
        self.assertTrue(os.path.exists(f"{self.cache}/modele/model.safetensors"))

    def test_hugging_face_when_the_nas_copy_is_not_whole(self):
        self.archive(complete=False)
        self.assertTrue(self.run_preparer())

    def test_nothing_to_do_the_second_time(self):
        self.archive()
        self.run_preparer()
        with mock.patch.object(stt_preparer, "from_nas") as nas:
            self.run_preparer()
        self.assertFalse(nas.called)


if __name__ == "__main__":
    unittest.main()
