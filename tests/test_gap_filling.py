"""Check short unknown-gap filling on hand-made timelines."""

import unittest

import numpy as np
import pandas as pd

from src.gap_filling import fill_short_unknown


def timeline(*segments):
    rows, start = [], 0.0
    for chord, duration in segments:
        rows.append({"start_s": start, "end_s": start + duration, "chord": chord, "score": 0.8})
        start += duration
    return pd.DataFrame(rows)


def chords(frame):
    return list(frame["chord"])


class GapFillingChecks(unittest.TestCase):
    def test_same_chord_on_both_sides_removes_both_boundaries(self):
        result = fill_short_unknown(timeline(("G:maj", 1.0), ("unknown", 0.2), ("G:maj", 1.0)), 0.4)
        self.assertEqual(chords(result), ["G:maj"])
        self.assertAlmostEqual(result.end_s.iloc[-1], 2.2)

    def test_different_chords_split_the_gap_at_its_midpoint(self):
        result = fill_short_unknown(timeline(("G:maj", 1.0), ("unknown", 0.4), ("C:maj", 1.0)), 0.4)
        self.assertEqual(chords(result), ["G:maj", "C:maj"])
        self.assertAlmostEqual(result.start_s.iloc[1], 1.2)

    def test_split_position_places_the_single_boundary(self):
        original = timeline(("G:maj", 1.0), ("unknown", 0.6), ("C:maj", 1.0))
        for split, boundary in [("start", 1.0), ("middle", 1.3), ("end", 1.6)]:
            result = fill_short_unknown(original, 0.6, split=split)
            self.assertEqual(chords(result), ["G:maj", "C:maj"], split)
            self.assertAlmostEqual(result.start_s.iloc[1], boundary, msg=split)
            self.assertAlmostEqual(result.end_s.iloc[-1], 2.6)
        with self.assertRaises(ValueError):
            fill_short_unknown(original, 0.6, split="left")

    def test_split_position_does_not_change_same_chord_fills(self):
        original = timeline(
            ("G:maj", 1.0), ("unknown", 0.2), ("G:maj", 1.0), ("unknown", 0.4), ("C:maj", 1.0)
        )
        for split, boundary in [("start", 2.2), ("middle", 2.4), ("end", 2.6)]:
            result = fill_short_unknown(original, 0.4, split=split)
            self.assertEqual(chords(result), ["G:maj", "C:maj"], split)
            self.assertAlmostEqual(result.start_s.iloc[1], boundary, msg=split)

    def test_long_gaps_and_recording_edges_stay_unknown(self):
        long_gap = timeline(("G:maj", 1.0), ("unknown", 0.6), ("G:maj", 1.0))
        self.assertEqual(chords(fill_short_unknown(long_gap, 0.4)), ["G:maj", "unknown", "G:maj"])
        edges = timeline(("unknown", 0.2), ("G:maj", 1.0), ("unknown", 0.2))
        self.assertEqual(chords(fill_short_unknown(edges, 0.8)), ["unknown", "G:maj", "unknown"])

    def test_zero_threshold_is_identity_and_timeline_stays_complete(self):
        original = timeline(
            ("G:maj", 1.0), ("unknown", 0.2), ("G:maj", 0.6), ("unknown", 0.2), ("C:maj", 1.0)
        )
        pd.testing.assert_frame_equal(fill_short_unknown(original, 0.0), original)
        filled = fill_short_unknown(original, 0.2)
        self.assertEqual(chords(filled), ["G:maj", "C:maj"])
        self.assertAlmostEqual(filled.start_s.iloc[0], 0.0)
        self.assertAlmostEqual(filled.end_s.iloc[-1], 3.0)
        np.testing.assert_allclose(filled.start_s.iloc[1:], filled.end_s.iloc[:-1])

    def test_consecutive_different_chord_gaps_and_zero_width_segments(self):
        chain = timeline(
            ("A:min", 1.0), ("unknown", 0.2), ("C:maj", 1.0), ("unknown", 0.4), ("G:maj", 1.0)
        )
        result = fill_short_unknown(chain, 0.4, split="end")
        self.assertEqual(chords(result), ["A:min", "C:maj", "G:maj"])
        np.testing.assert_allclose(result.start_s.iloc[1:], [1.2, 2.6])
        zero_width = timeline(("G:maj", 1.0), ("unknown", 0.0), ("G:maj", 1.0))
        for gap in (0.0, 0.4):
            self.assertEqual(chords(fill_short_unknown(zero_width, gap)), ["G:maj"])

    def test_rejects_negative_threshold(self):
        with self.assertRaises(ValueError):
            fill_short_unknown(timeline(("G:maj", 1.0)), -0.1)


if __name__ == "__main__":
    unittest.main()
