"""Prevent split leakage even when Python assertions are disabled."""

import unittest
import pandas as pd
from src.splits import split_data


class SplitChecks(unittest.TestCase):
    def test_duplicate_guitarist_assignment_is_rejected(self):
        with self.assertRaises(ValueError):
            split_data(
                pd.DataFrame(),
                ["C:maj"],
                {"train": ["00"], "validation": ["00"], "test": ["01"]},
            )

    def test_missing_declared_class_is_rejected(self):
        frame = pd.DataFrame(
            [
                {
                    "segment_id": str(i),
                    "recording_id": str(i),
                    "guitarist_id": f"{i:02}",
                    "target_chord": "C:maj",
                }
                for i in range(3)
            ]
        )
        with self.assertRaises(ValueError):
            split_data(
                frame,
                ["C:maj", "C:min"],
                {"train": ["00"], "validation": ["01"], "test": ["02"]},
            )


if __name__ == "__main__":
    unittest.main()
