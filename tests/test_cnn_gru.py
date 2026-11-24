"""Check the CNN+GRU variant: geometry, serialization, crop, and controlled size."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import tensorflow as tf

from src.cnn import build_cnn
from src.cnn_gru import build_cnn_gru

# One-second clip: 1 + (22050 - 2048) // 512 = 40 STFT frames.
ONE_SECOND_SHAPE = (1025, 40, 1)


class CNNGRUChecks(unittest.TestCase):
    def test_trains_saves_and_ignores_cropped_frequencies(self):
        tf.keras.utils.set_random_seed(42)
        model = build_cnn_gru(ONE_SECOND_SHAPE, 18)
        inputs = (
            np.random.default_rng(42)
            .normal(size=(2, *ONE_SECOND_SHAPE))
            .astype("float32")
        )
        weights = model.get_layer("temporal_gru").get_weights()[0].copy()
        loss = model.train_on_batch(inputs, np.array([0, 1], dtype="int32"))
        self.assertTrue(np.isfinite(loss).all())
        self.assertFalse(
            np.array_equal(weights, model.get_layer("temporal_gru").get_weights()[0])
        )
        expected = model(inputs, training=False).numpy()
        np.testing.assert_allclose(expected.sum(axis=1), 1.0, atol=1e-6)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.keras"
            model.save(path)
            restored = tf.keras.models.load_model(path, compile=False)
            np.testing.assert_allclose(
                restored(inputs, training=False), expected, atol=1e-6
            )
        modified = inputs.copy()
        modified[:, 372:, :, :] += 100.0
        np.testing.assert_allclose(model(modified, training=False), expected, atol=1e-6)

    def test_recurrent_summary_sees_ten_ordered_frames(self):
        model = build_cnn_gru(ONE_SECOND_SHAPE, 18)
        self.assertEqual(model.get_layer("frames").output.shape[1:], (10, 93 * 16))
        self.assertEqual(model.get_layer("temporal_gru").output.shape[1:], (32,))

    def test_size_stays_comparable_to_selected_cnn(self):
        cnn = build_cnn(ONE_SECOND_SHAPE, 18).count_params()
        gru = build_cnn_gru(ONE_SECOND_SHAPE, 18).count_params()
        self.assertGreater(gru, cnn)
        self.assertLess(gru - cnn, 10000)

    def test_rejects_invalid_geometry(self):
        with self.assertRaises(ValueError):
            build_cnn_gru((1025, 40, 2), 18)
        with self.assertRaises(ValueError):
            build_cnn_gru((1025, 4, 1), 18)


if __name__ == "__main__":
    unittest.main()
