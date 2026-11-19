"""Chord label mapping and baseline class selection."""

import re
import pandas as pd

from .music_theory import NATURAL_NOTES, NOTE_NAMES

SIMPLE_CHORD_PATTERN = re.compile("([A-G])([#b]?):(maj|min)(?:/([^/]+))?")


def classify_simple_chord(label):
    """Map exact major/minor triads; keep extensions outside the baseline scope."""
    if not isinstance(label, str):
        return (None, "missing_label")
    match = SIMPLE_CHORD_PATTERN.fullmatch(label)
    if match is None:
        return (None, "outside_simple_triad_scope")
    note, accidental, quality, bass = match.groups()
    allowed_bass = {"1", "3", "5"} if quality == "maj" else {"1", "b3", "5"}
    if bass is not None and bass not in allowed_bass:
        return (None, "unsupported_bass")
    accidental_offset = {"": 0, "#": 1, "b": -1}[accidental]
    pitch_class = (NATURAL_NOTES[note] + accidental_offset) % 12
    target_chord = f"{NOTE_NAMES[pitch_class]}:{quality}"
    return (target_chord, "accepted")


def select_classes(
    comp_segments_df,
    recordings_df,
    min_segments_per_class=20,
    min_recordings_per_class=6,
    min_guitarists_per_class=4,
):
    candidate_segments_df = comp_segments_df[
        comp_segments_df["annotation_type"] == "performed"
    ].copy()
    decisions = [
        classify_simple_chord(label) for label in candidate_segments_df["chord_label"]
    ]
    candidate_segments_df["target_chord"] = [decision[0] for decision in decisions]
    candidate_segments_df["selection_reason"] = [decision[1] for decision in decisions]
    simple_segments_df = candidate_segments_df[
        candidate_segments_df["target_chord"].notna()
    ].copy()
    class_summary_df = (
        simple_segments_df.groupby("target_chord")
        .agg(
            segment_count=("segment_index", "count"),
            recording_count=("recording_id", "nunique"),
            guitarist_count=("guitarist_id", "nunique"),
            total_duration_s=("duration_s", "sum"),
            median_duration_s=("duration_s", "median"),
        )
        .reset_index()
        .sort_values("segment_count", ascending=False)
    )
    guitarist_coverage_df = pd.crosstab(
        simple_segments_df["target_chord"], simple_segments_df["guitarist_id"]
    )
    class_summary_df["selected"] = (
        (class_summary_df["segment_count"] >= min_segments_per_class)
        & (class_summary_df["recording_count"] >= min_recordings_per_class)
        & (class_summary_df["guitarist_count"] >= min_guitarists_per_class)
    )
    selected_classes = sorted(
        class_summary_df.loc[class_summary_df["selected"], "target_chord"].tolist()
    )
    if len(selected_classes) < 2:
        raise ValueError(
            "Fewer than two classes meet the thresholds. Review class coverage before changing the criteria."
        )
    selected_segments_df = simple_segments_df[
        simple_segments_df["target_chord"].isin(selected_classes)
    ].copy()
    class_to_id = {chord: index for (index, chord) in enumerate(selected_classes)}
    selected_segments_df["class_id"] = selected_segments_df["target_chord"].map(
        class_to_id
    )
    selected_segments_df["segment_id"] = (
        selected_segments_df["recording_id"]
        + ":"
        + selected_segments_df["segment_index"].astype(str)
    )
    if selected_segments_df["segment_id"].duplicated().any():
        raise ValueError("Duplicate segment identifiers found.")
    if recordings_df.duplicated(["recording_id", "capture"]).any():
        raise ValueError("Duplicate recording/capture pairs found.")
    audio_paths_df = (
        recordings_df.pivot(
            index="recording_id", columns="capture", values="audio_path"
        )
        .rename(columns={"microphone": "microphone_path", "pickup": "pickup_path"})
        .reset_index()
    )
    audio_paths_df.columns.name = None
    selected_segments_df = selected_segments_df.merge(
        audio_paths_df, on="recording_id", how="left", validate="many_to_one"
    )
    if selected_segments_df[["microphone_path", "pickup_path"]].isna().any().any():
        raise ValueError("Missing audio capture for a selected segment.")
    return (
        candidate_segments_df,
        simple_segments_df,
        class_summary_df,
        guitarist_coverage_df,
        selected_classes,
        selected_segments_df,
        class_to_id,
    )
