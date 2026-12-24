"""Tests of the decision models' proof of concept: python3 -m unittest."""
import unittest

import decision


class Decision(unittest.TestCase):
    def test_every_case_has_an_answer_the_question_allows(self):
        cat = decision.catalogue()
        self.assertEqual(len({m["id"] for m in cat["modeles"]}), len(cat["modeles"]))
        for use in cat["usages"]:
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


if __name__ == "__main__":
    unittest.main()
