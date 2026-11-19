"""Temporal checks for edge alignment, multiple chords, silence, and metric denominators."""

import tempfile
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import soundfile as sf

from src.inference import centered_clip, predict_audio_timeline
from src.temporal_metrics import score_timeline, aggregate_temporal_metrics


class TemporalPipelineChecks(unittest.TestCase):
    def test_centered_padding_does_not_move_audio(self):
        clip, fraction, rms = centered_clip(np.arange(1, 7, dtype="float32"), 1, 6)
        np.testing.assert_array_equal(clip, [0, 0, 1, 2, 3, 4])
        self.assertAlmostEqual(fraction, 1 / 3)
        self.assertGreater(rms, 0)

    def test_multiple_chords_and_silent_audio_cover_the_whole_recording(self):
        class SpectralModel:
            def predict(self, inputs, verbose=0):
                # Independent test double: choose between 220 and 440 Hz energy bins.
                energy = inputs[..., 0].mean(axis=2)
                choose_high = energy[:, 39:43].sum(axis=1) > energy[:, 18:23].sum(
                    axis=1
                )
                return np.array(
                    [[0.05, 0.95] if high else [0.95, 0.05] for high in choose_high]
                )

        config = {
            "sample_rate": 22050,
            "clip_duration_seconds": 0.5,
            "n_fft": 2048,
            "hop_length": 512,
            "stft_center": False,
            "train_mean": 0.0,
            "train_std": 1.0,
            "class_to_id": {"low": 0, "high": 1},
        }
        time = np.arange(22050 * 3) / 22050
        audio = 0.1 * np.sin(2 * np.pi * np.where(time < 1.5, 220, 440) * time)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "two_regions.wav"
            sf.write(path, audio, 22050)
            result = predict_audio_timeline(
                SpectralModel(), path, config, step_s=0.1, smoothing_frames=1
            )
            self.assertEqual(result.chord.tolist(), ["low", "high"])
            self.assertLessEqual(abs(result.iloc[1].start_s - 1.5), 0.1)
            self.assertEqual(result.iloc[0].start_s, 0)
            self.assertEqual(result.iloc[-1].end_s, 3)
            sf.write(path, np.zeros(22050), 22050)
            silence = predict_audio_timeline(SpectralModel(), path, config)
            self.assertEqual(silence.chord.tolist(), ["unknown"])
            self.assertEqual(silence.iloc[0].score, 0)

    def test_metrics_keep_unsupported_chords_and_weight_actual_durations(self):
        reference = pd.DataFrame(
            [
                dict(
                    start_s=0.0,
                    end_s=1.0,
                    target_chord="C:maj",
                    target_supported=True,
                    chord_label="C:maj/1",
                ),
                dict(
                    start_s=1.0,
                    end_s=4.0,
                    target_chord=None,
                    target_supported=False,
                    chord_label="C:maj7/1",
                ),
            ]
        )
        predicted = pd.DataFrame(
            [
                dict(start_s=0.0, end_s=0.5, chord="C:maj"),
                dict(start_s=0.5, end_s=2.0, chord="unknown"),
                dict(start_s=2.0, end_s=4.0, chord="C:maj"),
            ]
        )
        metrics = score_timeline(reference, predicted, 4.0)
        self.assertEqual(metrics["supported_time_accuracy"], 0.5)
        self.assertEqual(metrics["reference_vocabulary_coverage"], 0.25)
        self.assertAlmostEqual(metrics["unsupported_rejection_rate"], 1 / 3)
        self.assertEqual(metrics["prediction_coverage"], 2.5 / 4)
        # Micro-aggregation must use summed seconds, not average the .5 and 1 rates.
        second = score_timeline(
            pd.DataFrame(
                [
                    dict(
                        start_s=0.0,
                        end_s=9.0,
                        target_chord="C:maj",
                        target_supported=True,
                        chord_label="C:maj/1",
                    )
                ]
            ),
            pd.DataFrame([dict(start_s=0.0, end_s=9.0, chord="C:maj")]),
            9.0,
        )
        aggregate = aggregate_temporal_metrics(pd.DataFrame([metrics, second]))
        self.assertEqual(aggregate["supported_time_accuracy"], 0.95)

    def test_repeated_reference_labels_are_not_false_change_boundaries(self):
        reference = pd.DataFrame(
            [
                dict(
                    start_s=0.0,
                    end_s=1.0,
                    target_chord="C:maj",
                    target_supported=True,
                    chord_label="C:maj/1",
                ),
                dict(
                    start_s=1.0,
                    end_s=2.0,
                    target_chord="C:maj",
                    target_supported=True,
                    chord_label="C:maj/3",
                ),
            ]
        )
        predicted = pd.DataFrame([dict(start_s=0.0, end_s=2.0, chord="C:maj")])
        metrics = score_timeline(reference, predicted, 2.0)
        self.assertEqual(metrics["reference_boundaries"], 0)
        self.assertEqual(metrics["supported_time_accuracy"], 1)
        with self.assertRaises(ValueError):
            score_timeline(
                reference,
                pd.DataFrame([dict(start_s=0.5, end_s=2.0, chord="C:maj")]),
                2.0,
            )

    def test_prediction_coverage_includes_audio_beyond_rounded_annotation_end(self):
        reference = pd.DataFrame(
            [
                dict(
                    start_s=0.0,
                    end_s=1.9995,
                    target_chord="C:maj",
                    target_supported=True,
                    chord_label="C:maj/1",
                )
            ]
        )
        predicted = pd.DataFrame([dict(start_s=0.0, end_s=2.0, chord="C:maj")])
        metrics = score_timeline(reference, predicted, 2.0)
        self.assertEqual(metrics["prediction_coverage"], 1.0)
        self.assertEqual(metrics["supported_duration_s"], 1.9995)


if __name__ == "__main__":
    unittest.main()
