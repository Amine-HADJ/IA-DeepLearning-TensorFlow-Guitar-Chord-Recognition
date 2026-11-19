"""Pure grouped splitting with checks that remain active under python -O."""

from itertools import combinations
import pandas as pd


def split_data(selected_segments_df, selected_classes, split_guitarists):
    """Return split tables; never evaluate model predictions or fit normalization."""
    if set(split_guitarists) != {"train", "validation", "test"}:
        raise ValueError("Expected exactly train, validation, and test assignments.")
    assigned = [
        str(player).zfill(2)
        for players in split_guitarists.values()
        for player in players
    ]
    if len(assigned) != len(set(assigned)):
        raise ValueError("Each guitarist must belong to exactly one split.")
    guitarist_to_split = {
        str(player).zfill(2): name
        for name, players in split_guitarists.items()
        for player in players
    }
    frame = selected_segments_df.copy()
    frame["guitarist_id"] = frame["guitarist_id"].astype(str).str.zfill(2)
    frame["split"] = frame["guitarist_id"].map(guitarist_to_split)
    if frame["split"].isna().any() or not frame["segment_id"].is_unique:
        raise ValueError("Unassigned guitarists or duplicate source segments.")
    splits = {
        name: frame.loc[frame["split"] == name].copy()
        for name in ["train", "validation", "test"]
    }
    for first, second in combinations(splits, 2):
        for column in ["guitarist_id", "recording_id", "segment_id"]:
            if set(splits[first][column]) & set(splits[second][column]):
                raise ValueError(f"Shared {column}: {first} / {second}.")
    summary = (
        frame.groupby("split")
        .agg(
            intervals=("segment_id", "count"),
            recordings=("recording_id", "nunique"),
            guitarists=("guitarist_id", "nunique"),
        )
        .reindex(["train", "validation", "test"])
    )
    counts = (
        pd.crosstab(frame["target_chord"], frame["split"])
        .reindex(
            index=selected_classes,
            columns=["train", "validation", "test"],
            fill_value=0,
        )
        .fillna(0)
        .astype(int)
    )
    if (counts == 0).any().any():
        raise ValueError(
            "A declared class is absent from a split; review the protocol explicitly."
        )
    return frame, splits, summary, counts, guitarist_to_split
