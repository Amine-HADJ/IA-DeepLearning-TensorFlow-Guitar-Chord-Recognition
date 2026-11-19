"""Focused checks for boundaries, unknown labels, and temporal leakage."""

import unittest
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from src.labels import classify_simple_chord
from src.segmentation import boundary_metrics, probabilities_to_timeline
from src.sequences import build_window_manifest
from src.symbolic import explain_chord
from src.inference import predict_audio_timeline


class TemporalChecks(unittest.TestCase):
    def test_simple_mapping_preserves_scope(self):
        self.assertEqual(classify_simple_chord("Db:maj/3")[0], "C#:maj")
        self.assertIsNone(classify_simple_chord("C:maj7/1")[0])
        self.assertIsNone(classify_simple_chord("C:maj(*5)/1")[0])

    def test_boundaries_match_one_to_one(self):
        metrics = boundary_metrics([1.0, 2.0], [0.95, 1.05, 2.1], 0.2)
        self.assertEqual(metrics["matched_boundaries"], 2)
        self.assertAlmostEqual(metrics["boundary_precision"], 2 / 3)
        self.assertEqual(metrics["boundary_recall"], 1.0)

    def test_probabilities_cover_recording_and_keep_uncertainty(self):
        scores = np.array([[0.9, 0.1], [0.52, 0.48], [0.1, 0.9]])
        result = probabilities_to_timeline(
            scores,
            [0.5, 1.5, 2.5],
            3.0,
            ["C:maj", "G:maj"],
            smoothing_frames=1,
        )
        self.assertEqual(result["chord"].tolist(), ["C:maj", "unknown", "G:maj"])
        self.assertEqual(result.iloc[0].start_s, 0.0)
        self.assertEqual(result.iloc[-1].end_s, 3.0)
        np.testing.assert_allclose(
            result.end_s.to_numpy()[:-1], result.start_s.to_numpy()[1:]
        )

    def test_windows_keep_unsupported_regions_and_mark_transitions(self):
        common = {
            "recording_id": "r",
            "guitarist_id": "00",
            "split": "train",
            "audio_duration_s": 2.0,
            "microphone_path": "r.wav",
        }
        sequence = pd.DataFrame(
            [
                dict(
                    common,
                    start_s=0.0,
                    end_s=1.0,
                    chord_label="C:maj/1",
                    target_chord="C:maj",
                    class_id=0,
                    target_supported=True,
                ),
                dict(
                    common,
                    start_s=1.0,
                    end_s=2.0,
                    chord_label="C:maj7/1",
                    target_chord=None,
                    class_id=pd.NA,
                    target_supported=False,
                ),
            ]
        )
        windows = build_window_manifest(sequence, 0.5, 0.25)
        self.assertEqual(len(windows), 8)
        self.assertTrue(windows["crosses_boundary"].any())
        unsupported = windows[windows["chord_label"] == "C:maj7/1"]
        self.assertFalse(unsupported["usable_for_classification"].any())
        self.assertFalse(windows.iloc[-1].usable_for_classification)
        self.assertEqual(set(windows["split"]), {"train"})

    def test_symbolic_explanation(self):
        self.assertEqual(explain_chord("A:min")["notes"], ["A", "C", "E"])

    def test_inference_processes_the_full_audio(self):
        class FixedModel:
            processed_windows = 0

            def predict(self, inputs, verbose=0):
                self.processed_windows += len(inputs)
                return np.tile([0.9, 0.1], (len(inputs), 1))

        model = FixedModel()
        config = {
            "sample_rate": 22050,
            "clip_duration_seconds": 0.5,
            "n_fft": 2048,
            "hop_length": 512,
            "stft_center": False,
            "train_mean": 0.0,
            "train_std": 1.0,
            "class_to_id": {"C:maj": 0, "G:maj": 1},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ten_seconds.wav"
            time = np.arange(220500) / 22050
            sf.write(path, 0.1 * np.sin(2 * np.pi * 220 * time), 22050)
            result = predict_audio_timeline(model, path, config, step_s=0.5)
        self.assertEqual(model.processed_windows, 20)
        self.assertEqual(result.iloc[0].start_s, 0.0)
        self.assertAlmostEqual(result.iloc[-1].end_s, 10.0)
        self.assertEqual(result["chord"].tolist(), ["C:maj"])


if __name__ == "__main__":
    unittest.main()
