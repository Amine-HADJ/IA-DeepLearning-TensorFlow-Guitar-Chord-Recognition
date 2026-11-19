"""Check serialization, ordered validation, and the shared training lifecycle."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import tensorflow as tf

from src.cnn import build_cnn
from src.mlp import train_mlp_experiments
from src.training import make_dataset, validation_metrics


class CNNTrainingChecks(unittest.TestCase):
    def test_saved_cnn_preserves_preprocessing_and_predictions(self):
        tf.keras.utils.set_random_seed(42)
        model = build_cnn((1025, 83, 1), 18)
        inputs = (
            np.random.default_rng(42).normal(size=(2, 1025, 83, 1)).astype("float32")
        )
        weights = model.get_layer("convolution_1").get_weights()[0].copy()
        loss = model.train_on_batch(inputs, np.array([0, 1], dtype="int32"))
        self.assertTrue(np.isfinite(loss).all())
        self.assertFalse(
            np.array_equal(weights, model.get_layer("convolution_1").get_weights()[0])
        )
        expected = model(inputs, training=False).numpy()
        self.assertLess(model.count_params(), 200000)
        np.testing.assert_allclose(expected.sum(axis=1), 1.0, atol=1e-6)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.keras"
            model.save(path)
            restored = tf.keras.models.load_model(path, compile=False)
            np.testing.assert_allclose(
                restored(inputs, training=False), expected, atol=1e-6
            )
        # Discarded high-frequency bins cannot affect predictions.
        modified = inputs.copy()
        modified[:, 372:, :, :] += 100.0
        np.testing.assert_allclose(model(modified, training=False), expected, atol=1e-6)

    def test_validation_pipeline_keeps_every_label_in_order(self):
        features = np.arange(35, dtype="float32").reshape(7, 5)
        labels = np.arange(7, dtype="int32")
        dataset = make_dataset(features, labels, batch_size=3)
        observed = np.concatenate([batch_labels.numpy() for _, batch_labels in dataset])
        np.testing.assert_array_equal(observed, labels)

    def test_shared_runner_selects_and_reloads_a_real_model(self):
        rng = np.random.default_rng(12)
        train = rng.normal(size=(18, 12)).astype("float32")
        val = rng.normal(size=(6, 12)).astype("float32")
        train_y = np.arange(18, dtype="int32") % 3
        val_y = np.arange(6, dtype="int32") % 3
        with tempfile.TemporaryDirectory() as directory:
            table, histories, model = train_mlp_experiments(
                train,
                train_y,
                val,
                val_y,
                ["A", "B", "C"],
                [
                    {"hidden_units": (4,), "learning_rate": 0.001, "seed": 7},
                    {"hidden_units": (8,), "learning_rate": 0.001, "seed": 21},
                ],
                directory,
                {},
                {"fit_split": "train"},
                epochs=2,
                batch_size=6,
            )
            metrics = validation_metrics(val_y, model(val, training=False).numpy(), 3)
            self.assertAlmostEqual(
                metrics["validation/macro_f1"], table.iloc[0].validation_macro_f1
            )
            self.assertEqual(len(histories), 2)
            self.assertEqual(set(table["seed"]), {7, 21})
            for _, row in table.iterrows():
                saved = json.loads(
                    (Path(directory) / f"{row['name']}-config.json").read_text()
                )
                self.assertEqual(saved["seed"], row["seed"])
            config = json.loads((Path(directory) / "best-config.json").read_text())
            self.assertEqual(config["classes"], ["A", "B", "C"])
            self.assertTrue((Path(directory) / "normalization.json").exists())


if __name__ == "__main__":
    unittest.main()
