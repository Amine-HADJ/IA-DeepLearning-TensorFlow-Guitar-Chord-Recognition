"""Checks for non-destructive augmentation, reproducible fingerprints, and guarded selection."""

import unittest
import numpy as np
import pandas as pd

from src.augmentation import augment_waveforms
from src.training import input_fingerprint
from src.temporal_search import select_temporal_configuration


class ControlledExperimentChecks(unittest.TestCase):
    def test_noise_has_configured_snr_and_does_not_modify_source_or_silence(self):
        source = np.stack([np.sin(np.arange(4096) * 0.12), np.zeros(4096)]).astype(
            "float32"
        )
        original = source.copy()
        result = augment_waveforms(source, gain_db=(0.0, 0.0), snr_db=(30.0, 30.0))
        np.testing.assert_array_equal(source, original)
        np.testing.assert_array_equal(
            result, augment_waveforms(source, gain_db=(0.0, 0.0), snr_db=(30.0, 30.0))
        )
        np.testing.assert_array_equal(result[1], source[1])
        measured_snr = 20 * np.log10(
            np.linalg.norm(source[0]) / np.linalg.norm(result[0] - source[0])
        )
        self.assertAlmostEqual(float(measured_snr), 30.0, places=3)

    def test_fingerprint_detects_contents_and_dtype_changes(self):
        values = np.arange(12, dtype="float32").reshape(3, 4)
        self.assertEqual(input_fingerprint(values), input_fingerprint(values.copy()))
        self.assertNotEqual(
            input_fingerprint(values), input_fingerprint(values.astype("float64"))
        )
        modified = values.copy()
        modified[0, 0] = 1.0
        self.assertNotEqual(input_fingerprint(values), input_fingerprint(modified))

    def test_high_boundary_f1_cannot_hide_low_recognition_or_missing_oov_rejection(
        self,
    ):
        candidates = pd.DataFrame(
            [
                dict(
                    context_seconds=0.5,
                    step_s=0.1,
                    supported_time_accuracy=0.5,
                    supported_prediction_coverage=0.9,
                    unsupported_rejection_rate=0.3,
                    boundary_f1=0.9,
                ),
                dict(
                    context_seconds=1.0,
                    step_s=0.1,
                    supported_time_accuracy=0.9,
                    supported_prediction_coverage=0.95,
                    unsupported_rejection_rate=0.0,
                    boundary_f1=0.8,
                ),
                dict(
                    context_seconds=2.0,
                    step_s=0.1,
                    supported_time_accuracy=0.85,
                    supported_prediction_coverage=0.9,
                    unsupported_rejection_rate=0.25,
                    boundary_f1=0.4,
                ),
            ]
        )
        selected = select_temporal_configuration(candidates)
        self.assertEqual(selected["context_seconds"], 2.0)
        self.assertTrue(selected["selection_constraints_met"])
        selected = select_temporal_configuration(candidates, min_accuracy=0.99)
        self.assertFalse(selected["selection_constraints_met"])


if __name__ == "__main__":
    unittest.main()
