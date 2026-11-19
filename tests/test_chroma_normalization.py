"""Feature normalization must not learn from held-out values."""

import unittest
import numpy as np

from src.features import standardize_feature_vectors


class ChromaNormalizationChecks(unittest.TestCase):
    def test_validation_values_do_not_change_training_statistics(self):
        train = np.array([[0.0, 2.0], [2.0, 4.0]], dtype=np.float32)
        first, stats_a = standardize_feature_vectors(
            {"train": train, "validation": np.array([[100.0, 200.0]])}
        )
        second, stats_b = standardize_feature_vectors(
            {"train": train, "validation": np.array([[-1000.0, 9000.0]])}
        )
        self.assertEqual(stats_a, stats_b)
        np.testing.assert_allclose(first["train"], second["train"])
        np.testing.assert_allclose(first["train"].mean(axis=0), 0.0)
        np.testing.assert_allclose(first["train"].std(axis=0), 1.0)

    def test_constant_feature_is_finite_and_zero_on_training(self):
        inputs, stats = standardize_feature_vectors(
            {
                "train": np.array([[3.0, 1.0], [3.0, 2.0]], dtype=np.float32),
                "validation": np.array([[4.0, 3.0]], dtype=np.float32),
            }
        )
        self.assertTrue(np.isfinite(inputs["validation"]).all())
        np.testing.assert_array_equal(inputs["train"][:, 0], 0.0)
        self.assertEqual(stats["std"][0], 1.0)


if __name__ == "__main__":
    unittest.main()
