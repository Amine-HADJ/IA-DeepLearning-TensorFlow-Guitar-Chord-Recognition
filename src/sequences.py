"""Complete sequence inventories, duration statistics, and window labels."""

import numpy as np
import pandas as pd

from .labels import classify_simple_chord


def build_sequence_inventory(
    comp_segments, recordings, guitarist_to_split, class_to_id
):
    """Keep unsupported chords on the timeline instead of creating gaps."""
    sequence = comp_segments.query("annotation_type == 'performed'").copy()
    sequence["guitarist_id"] = sequence["guitarist_id"].astype(str).str.zfill(2)
    sequence["split"] = sequence["guitarist_id"].map(guitarist_to_split)
    if sequence["split"].isna().any():
        raise ValueError("A sequence guitarist has no split assignment.")
    sequence["target_chord"] = [
        classify_simple_chord(x)[0] for x in sequence["chord_label"]
    ]
    sequence["class_id"] = sequence["target_chord"].map(class_to_id).astype("Int64")
    sequence["target_supported"] = sequence["class_id"].notna()
    paths = recordings.pivot(
        index="recording_id", columns="capture", values="audio_path"
    )
    paths = paths.rename(
        columns={"microphone": "microphone_path", "pickup": "pickup_path"}
    )
    sequence = sequence.merge(paths, on="recording_id", validate="many_to_one")
    return sequence.sort_values(["recording_id", "start_s"]).reset_index(drop=True)


def duration_summary(groups):
    """Describe annotated intervals; never infer boundaries from mean duration."""
    rows = []
    for name, dataframe in groups.items():
        values = dataframe["duration_s"]
        rows.append(
            {
                "scope": name,
                "intervals": len(values),
                "mean_s": values.mean(),
                "median_s": values.median(),
                "min_s": values.min(),
                "p05_s": values.quantile(0.05),
                "p95_s": values.quantile(0.95),
                "max_s": values.max(),
            }
        )
    return pd.DataFrame(rows)


def build_window_manifest(sequence, window_s=0.5, step_s=0.1, min_coverage=0.8):
    """Label overlapping windows by center time, keeping ambiguous/unknown rows."""
    if window_s <= 0 or step_s <= 0 or not 0 < min_coverage <= 1:
        raise ValueError("Invalid window or coverage settings.")
    rows = []
    for recording_id, intervals in sequence.groupby("recording_id", sort=True):
        intervals = intervals.sort_values("start_s")
        values = intervals.to_dict("records")
        duration = float(intervals["audio_duration_s"].iloc[0])
        # End windows at the actual recording boundary; final windows may need padding.
        for index, start in enumerate(np.arange(0, duration, step_s)):
            end = min(start + window_s, duration)
            center = (start + end) / 2
            matching = [r for r in values if r["start_s"] <= center < r["end_s"]]
            row = matching[0] if matching else None
            coverage = (
                max(0, min(end, row["end_s"]) - max(start, row["start_s"]))
                / (end - start)
                if row
                else 0.0
            )
            rows.append(
                {
                    "window_id": f"{recording_id}:window:{index}",
                    "recording_id": recording_id,
                    "guitarist_id": intervals["guitarist_id"].iloc[0],
                    "split": intervals["split"].iloc[0],
                    "start_s": start,
                    "end_s": end,
                    "center_s": center,
                    "microphone_path": intervals["microphone_path"].iloc[0],
                    "chord_label": row["chord_label"] if row else None,
                    "target_chord": row["target_chord"] if row else None,
                    "class_id": row["class_id"] if row else pd.NA,
                    "label_coverage": coverage,
                    "crosses_boundary": coverage < 1 - 1e-9,
                    "usable_for_classification": bool(
                        row
                        and row["target_supported"]
                        and coverage >= min_coverage
                        and end - start >= window_s - 1e-9
                    ),
                }
            )
    manifest = pd.DataFrame(rows)
    manifest["class_id"] = manifest["class_id"].astype("Int64")
    return manifest
