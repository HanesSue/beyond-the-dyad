"""Regression cases for candidate syntax/count corrections; not validity scores."""

from __future__ import annotations

import unittest

from baseline_features_v1 import extract


class CandidateCorrectionTests(unittest.TestCase):
    def test_requests_distinguish_auxiliary_questions_from_imperatives(self):
        for text, count, opportunity in [
            ("Do you want an alliance?", 0, 0),
            ("Please do you want an alliance?", 0, 0),
            ("Do the move now.", 0, 1),
            ("Please do the move now.", 0, 1),
            ("Talk to me.", 0, 1),
            ("Please talk to us.", 0, 1),
            ("Talk shows are popular.", 0, 0),
            ("I heard him talk to me.", 0, 0),
            ("Can you support me?", 1, 1),
        ]:
            with self.subTest(text=text):
                f = extract(text)["features"]["F07"]
                self.assertEqual((f["count"], f["opportunity"]), (count, opportunity))

    def test_contraction_opportunities_respect_position_and_negative_forms(self):
        for text, count, opportunity in [
            ("You have two units, which you have.", 0, 1),
            ("You can defend with two units, which you have.", 0, 0),
            ("Yes, I am.", 0, 0),
            ("I am ready.", 0, 1),
            ("I am ready, and you are.", 0, 1),
            ("I am. You are ready.", 0, 1),
            ("I have\nbeen waiting.", 0, 1),
            ("I do not.", 0, 1),
            ("I don't.", 1, 1),
            ("Are you? Yes, I am!", 0, 0),
            ("I am, however, ready.", 0, 1),
            ("France's proposal is clear.", 0, 0),
        ]:
            with self.subTest(text=text):
                f = extract(text)["features"]["F12"]
                self.assertEqual((f["count"], f["opportunity"]), (count, opportunity))

    def test_existing_missingness_and_conditional_scope_are_preserved(self):
        self.assertIsNone(extract("Okay.")["features"]["F17"]["value"])
        self.assertEqual(extract("I agree.")["features"]["F17"]["value"], 0)
        self.assertEqual(extract("Assuming France agrees, we can proceed.")["features"]["F18"]["count"], 0)
        self.assertEqual(extract("If France agrees, we can proceed.")["features"]["F18"]["count"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
