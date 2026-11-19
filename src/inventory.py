"""Recording inventories and file/capture consistency checks."""

import pandas as pd
import soundfile as sf
from IPython.display import display


def inspect_recordings(microphone_files, pickup_files, annotation_files):
    """Inspect paired captures; fail on missing annotations, unreadable audio, or invalid pairs."""
    annotation_by_id = {path.stem: path for path in annotation_files}
    if len(annotation_by_id) != len(annotation_files):
        raise ValueError("Duplicate annotation recording IDs found.")
    rows = []
    capture_groups = [
        ("microphone", microphone_files, "_mic"),
        ("pickup", pickup_files, "_mix"),
    ]
    for capture, audio_files, suffix in capture_groups:
        for audio_path in audio_files:
            recording_id = audio_path.stem.removesuffix(suffix)
            annotation_path = annotation_by_id.get(recording_id)
            name_parts = recording_id.split("_")
            row = {
                "recording_id": recording_id,
                "guitarist_id": name_parts[0],
                "performance": name_parts[-1],
                "capture": capture,
                "audio_path": str(audio_path),
                "annotation_path": (
                    str(annotation_path) if annotation_path is not None else None
                ),
                "duration_s": None,
                "sample_rate": None,
                "channels": None,
                "audio_error": None,
            }
            try:
                info = sf.info(str(audio_path))
                row["duration_s"] = info.duration
                row["sample_rate"] = info.samplerate
                row["channels"] = info.channels
            except (RuntimeError, OSError) as error:
                row["audio_error"] = str(error)
            rows.append(row)
    recordings_df = pd.DataFrame(rows)
    recordings_df["sample_rate"] = recordings_df["sample_rate"].astype("Int64")
    recordings_df["channels"] = recordings_df["channels"].astype("Int64")
    print("Audio files:", len(recordings_df))
    print("Unique interpretations:", recordings_df["recording_id"].nunique())
    display(recordings_df.head())
    missing_annotations = recordings_df[recordings_df["annotation_path"].isna()]
    unreadable_audio = recordings_df[recordings_df["audio_error"].notna()]
    capture_counts = pd.crosstab(
        recordings_df["recording_id"], recordings_df["capture"]
    ).reindex(columns=["microphone", "pickup"], fill_value=0)
    invalid_pairs = capture_counts[
        (capture_counts["microphone"] != 1) | (capture_counts["pickup"] != 1)
    ]
    print("Missing annotations:", len(missing_annotations))
    print("Unreadable audio files:", len(unreadable_audio))
    print("Incomplete or duplicate capture pairs:", len(invalid_pairs))
    if not missing_annotations.empty:
        display(missing_annotations.head())
    if not unreadable_audio.empty:
        display(unreadable_audio.head())
    if not invalid_pairs.empty:
        display(invalid_pairs.head())
    if (
        not missing_annotations.empty
        or not unreadable_audio.empty
        or not invalid_pairs.empty
    ):
        raise ValueError(
            "Recording inventory has missing, unreadable, or inconsistent files."
        )
    print("\nAudio formats:")
    display(
        recordings_df.groupby(["capture", "sample_rate", "channels"], dropna=False)
        .size()
        .rename("file_count")
        .reset_index()
    )
    print("\nDuration statistics, in seconds:")
    display(
        recordings_df.groupby("capture")["duration_s"]
        .agg(["count", "min", "mean", "max"])
        .round(2)
    )
    unique_recordings = recordings_df.drop_duplicates("recording_id")
    print("\nPerformance types:")
    display(unique_recordings["performance"].value_counts())
    print("Number of guitarists:", unique_recordings["guitarist_id"].nunique())
    return recordings_df
