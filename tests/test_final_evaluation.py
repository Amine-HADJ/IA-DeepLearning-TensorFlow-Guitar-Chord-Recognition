"""Keep the final protocol explicit and reject altered frozen settings."""

import json
from pathlib import Path
import tempfile
import unittest
import pandas as pd

from src.final_evaluation import freeze_system
from src.temporal_evaluation import evaluate_temporal_model


class FinalEvaluationChecks(unittest.TestCase):
    def test_final_freeze_rejects_a_changed_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "models/hybrid").mkdir(parents=True)
            selection = {
                "variant": "cnn",
                "alpha": 0,
                "model_path": "weights.keras",
                "model_config_path": "config.json",
                "decoder_config_path": "decoder.json",
            }
            (root / "models/hybrid/selection.json").write_text(json.dumps(selection))
            for name in ["weights.keras", "config.json", "decoder.json"]:
                (root / name).write_text("original")
            _, first = freeze_system(root, root / "results")
            _, repeated = freeze_system(root, root / "results")
            self.assertEqual(first, repeated)
            (root / "weights.keras").write_text("different weights")
            with self.assertRaises(ValueError):
                freeze_system(root, root / "results")

    def test_test_cannot_enter_the_default_validation_evaluator(self):
        frame = pd.DataFrame([{"split": "test", "guitarist_id": "05"}])
        with self.assertRaises(ValueError):
            evaluate_temporal_model(None, frame, {}, "missing.keras", "unused")
        config = {"split": {"guitarists": {"test": ["05"]}}}
        wrong = pd.DataFrame([{"split": "test", "guitarist_id": "03"}])
        with self.assertRaises(ValueError):
            evaluate_temporal_model(
                None, wrong, config, "missing.keras", "unused", evaluation_split="test"
            )


if __name__ == "__main__":
    unittest.main()
