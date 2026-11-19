"""JAMS inspection and original interval inventories."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from IPython.display import display


def inspect_annotations(annotation_files):
    """Display one JAMS example and both chord annotation types."""
    example_annotation_path = annotation_files[0]
    with example_annotation_path.open("r", encoding="utf-8") as file:
        example_jams = json.load(file)
    print("Annotation file:", example_annotation_path.name)
    print("Recording title:", example_jams["file_metadata"]["title"])
    print("Annotated duration:", example_jams["file_metadata"]["duration"], "seconds")
    namespaces = [annotation["namespace"] for annotation in example_jams["annotations"]]
    print("\nAvailable annotation types:")
    print(pd.Series(namespaces).value_counts())
    chord_annotations = [
        annotation
        for annotation in example_jams["annotations"]
        if annotation["namespace"] == "chord"
    ]
    for index, annotation in enumerate(chord_annotations):
        metadata = annotation.get("annotation_metadata", {})
        print(f"\nChord annotation {index + 1}")
        print("Data source:", metadata.get("data_source", ""))
        print("Annotation rules:", metadata.get("annotation_rules", ""))
        chord_preview_df = pd.DataFrame(annotation["data"])
        chord_preview_df["end_s"] = (
            chord_preview_df["time"] + chord_preview_df["duration"]
        )
        display(chord_preview_df[["time", "end_s", "duration", "value"]].head(10))


def inspect_segments(recordings_df):
    """Inventory original chord intervals and flag invalid times or missing labels."""
    unique_recordings = recordings_df.drop_duplicates("recording_id").copy()
    duration_by_recording = recordings_df.groupby("recording_id")["duration_s"].min()
    segment_rows = []
    for recording in unique_recordings.itertuples(index=False):
        annotation_path = Path(recording.annotation_path)
        with annotation_path.open("r", encoding="utf-8") as file:
            jams_data = json.load(file)
        chord_annotations = [
            annotation
            for annotation in jams_data["annotations"]
            if annotation["namespace"] == "chord"
        ]
        for annotation_index, annotation in enumerate(chord_annotations):
            annotation_metadata = annotation.get("annotation_metadata", {})
            data_source = annotation_metadata.get("data_source", "")
            annotation_type = (
                "performed"
                if "semi-automatic chord transcription" in data_source.lower()
                else "instructed"
            )
            for segment_index, observation in enumerate(annotation["data"]):
                start_s = float(observation["time"])
                duration_s = float(observation["duration"])
                segment_rows.append(
                    {
                        "recording_id": recording.recording_id,
                        "guitarist_id": recording.guitarist_id,
                        "performance": recording.performance,
                        "annotation_index": annotation_index,
                        "annotation_type": annotation_type,
                        "segment_index": segment_index,
                        "start_s": start_s,
                        "end_s": start_s + duration_s,
                        "duration_s": duration_s,
                        "chord_label": observation["value"],
                        "audio_duration_s": duration_by_recording[
                            recording.recording_id
                        ],
                    }
                )
    chord_segments_df = pd.DataFrame(segment_rows)
    print("Annotated intervals:", len(chord_segments_df))
    annotation_counts = chord_segments_df.groupby("annotation_type")[
        "recording_id"
    ].nunique()
    print("\nInterpretations per annotation type:")
    print(annotation_counts)
    display(chord_segments_df.head(10))
    TIME_TOLERANCE_S = 0.001
    time_columns = ["start_s", "end_s", "duration_s", "audio_duration_s"]
    finite_times = np.isfinite(
        chord_segments_df[time_columns].to_numpy(dtype=float)
    ).all(axis=1)
    chord_segments_df["timing_valid"] = (
        finite_times
        & (chord_segments_df["start_s"] >= 0)
        & (chord_segments_df["duration_s"] > 0)
        & (
            chord_segments_df["end_s"]
            <= chord_segments_df["audio_duration_s"] + TIME_TOLERANCE_S
        )
    )
    chord_segments_df["label_available"] = chord_segments_df[
        "chord_label"
    ].notna() & ~chord_segments_df["chord_label"].isin(["", "N", "X"])
    invalid_segments = chord_segments_df[~chord_segments_df["timing_valid"]]
    unavailable_labels = chord_segments_df[~chord_segments_df["label_available"]]
    print("Invalid time intervals:", len(invalid_segments))
    print("Unknown or no-chord labels:", len(unavailable_labels))
    if not invalid_segments.empty:
        display(invalid_segments.head(10))
    if not unavailable_labels.empty:
        display(unavailable_labels.head(10))
    comp_segments_df = chord_segments_df[
        (chord_segments_df["performance"] == "comp")
        & chord_segments_df["timing_valid"]
        & chord_segments_df["label_available"]
    ].copy()
    print("\nAccompaniment intervals available for inspection:")
    print(comp_segments_df["annotation_type"].value_counts())
    return (chord_segments_df, comp_segments_df)
