"""Fill short "unknown" gaps between known chords in a decoded timeline.

Observation on validation: most predicted boundaries are short chord <-> unknown
excursions, not chord <-> chord confusions, and no annotated GuitarSet chord lasts
less than one second. A short unknown gap is therefore treated as hesitation:

- same chord on both sides  -> the gap takes that chord (no boundary at all);
- different chords          -> one boundary inside the gap, placed at its start
  (gap goes to the next chord), its midpoint, or its end (the previous chord
  lasts until the next chord is first decoded).

Longer gaps, and gaps touching the start or end of the recording, stay "unknown"
so that out-of-vocabulary chords can still be rejected. This is a pure
post-processing of the decoder output: no model, threshold, or reference is used.
"""

import pandas as pd

UNKNOWN = "unknown"
SPLIT_POSITIONS = ("start", "middle", "end")
_TOLERANCE_S = 1e-6


def _merge_equal_neighbours(segments):
    merged = []
    for segment in segments:
        if merged and merged[-1]["chord"] == segment["chord"]:
            previous = merged[-1]
            total = (previous["end_s"] - previous["start_s"]) + (
                segment["end_s"] - segment["start_s"]
            )
            if total > 0:
                previous["score"] = (
                    previous["score"] * (previous["end_s"] - previous["start_s"])
                    + segment["score"] * (segment["end_s"] - segment["start_s"])
                ) / total
            previous["end_s"] = segment["end_s"]
        else:
            merged.append(dict(segment))
    return merged


def fill_short_unknown(timeline, max_gap_s, split="middle"):
    """Return a new timeline with unknown gaps of at most ``max_gap_s`` resolved.

    ``split`` places the single boundary of a gap between two different chords.
    """
    if not max_gap_s >= 0:
        raise ValueError("The maximum gap duration must be non-negative.")
    if split not in SPLIT_POSITIONS:
        raise ValueError(f"split must be one of {SPLIT_POSITIONS}.")
    required = {"start_s", "end_s", "chord", "score"}
    if not required.issubset(timeline.columns):
        raise ValueError(f"Timeline must contain {sorted(required)}.")
    segments = _merge_equal_neighbours(
        [
            row
            for row in timeline[["start_s", "end_s", "chord", "score"]].to_dict("records")
            if row["end_s"] - row["start_s"] > _TOLERANCE_S
        ]
    )
    if max_gap_s == 0 or len(segments) < 3:
        return pd.DataFrame(segments, columns=["start_s", "end_s", "chord", "score"])
    for index in range(1, len(segments) - 1):
        gap = segments[index]
        before, after = segments[index - 1], segments[index + 1]
        duration = gap["end_s"] - gap["start_s"]
        if (
            gap["chord"] != UNKNOWN
            or duration > max_gap_s + _TOLERANCE_S
            or before["chord"] == UNKNOWN
            or after["chord"] == UNKNOWN
        ):
            continue
        if before["chord"] == after["chord"]:
            gap["chord"] = before["chord"]
            gap["score"] = (before["score"] + after["score"]) / 2
        else:
            boundary = {
                "start": gap["start_s"],
                "middle": (gap["start_s"] + gap["end_s"]) / 2,
                "end": gap["end_s"],
            }[split]
            before["end_s"] = boundary
            after["start_s"] = boundary
            gap["end_s"] = gap["start_s"] = boundary  # removed below
    segments = [s for s in segments if s["end_s"] - s["start_s"] > _TOLERANCE_S]
    return pd.DataFrame(
        _merge_equal_neighbours(segments), columns=["start_s", "end_s", "chord", "score"]
    )
