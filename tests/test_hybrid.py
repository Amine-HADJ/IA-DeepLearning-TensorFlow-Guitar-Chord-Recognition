"""Check the mathematical limits, theoretical explanations, and harmonic veto."""

import unittest
import numpy as np

from src.hybrid import score_musical_profiles, combine_evidence, explain_window


class HybridChecks(unittest.TestCase):
    def test_rules_identify_a_theoretical_minor_triad(self):
        profile = np.zeros((1, 12))
        profile[0, [9, 0, 4]] = 1.0
        cosine, weights = score_musical_profiles(profile, ["A:maj", "A:min"])
        self.assertEqual(int(weights.argmax()), 1)
        self.assertAlmostEqual(cosine[0, 1], 1.0)
        trace = explain_window(
            profile[0],
            np.array([0.8, 0.2]),
            weights[0],
            cosine[0],
            ["A:maj", "A:min"],
            alpha=1.0,
        )
        self.assertEqual(trace["theoretical_notes"], "A, C, E")
        self.assertIn("not acoustic note transcription", trace["note_claim"])

    def test_zero_rule_weight_preserves_the_neural_baseline_exactly(self):
        neural = np.array([[0.9, 0.1], [0.2, 0.8]])
        cosine = np.array([[0.2, 0.9], [0.8, 0.1]])
        affinities = np.array([[0.1, 0.9], [0.8, 0.2]])
        weights, allowed = combine_evidence(neural, affinities, cosine, alpha=0.0)
        np.testing.assert_array_equal(weights, neural)
        self.assertTrue(allowed.all())

    def test_no_harmonic_evidence_triggers_rule_veto_and_invalid_inputs_fail(self):
        cosine, affinities = score_musical_profiles(
            np.zeros((1, 12)), ["C:maj", "C:min"]
        )
        weights, allowed = combine_evidence(
            np.array([[0.99, 0.01]]), affinities, cosine, alpha=0.25
        )
        self.assertFalse(allowed[0])
        self.assertAlmostEqual(weights.sum(), 1.0)
        with self.assertRaises(ValueError):
            score_musical_profiles(np.full((1, 12), -1.0), ["C:maj", "C:min"])
        with self.assertRaises(ValueError):
            combine_evidence(np.array([[3.0, 2.0]]), affinities, cosine)


if __name__ == "__main__":
    unittest.main()
