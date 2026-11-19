"""Exact duration-weighted chord scoring and micro-aggregated boundary evaluation."""

import numpy as np

from .segmentation import boundary_metrics


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _validate_intervals(frame, duration_s, require_full=False):
    starts, ends = frame["start_s"].to_numpy(float), frame["end_s"].to_numpy(float)
    if (
        len(frame) == 0
        or not np.isfinite([starts, ends]).all()
        or np.any(ends <= starts)
        or np.any(starts < -1e-6)
        or np.any(ends > duration_s + 0.002)
        or np.any(starts[1:] < ends[:-1] - 1e-6)
    ):
        raise ValueError(
            "Timeline intervals must be finite, ordered, and non-overlapping."
        )
    if require_full and (
        abs(starts[0]) > 1e-6
        or abs(ends[-1] - duration_s) > 0.002
        or not np.allclose(starts[1:], ends[:-1], atol=1e-6, rtol=0)
    ):
        raise ValueError("Timeline must cover the recording without gaps.")


def score_timeline(reference, predicted, duration_s, tolerance_s=0.2):
    """Do not reduce complex reference chords to major/minor to inflate recognition."""
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("Audio duration must be finite and positive.")
    reference, predicted = reference.reset_index(drop=True), predicted.reset_index(
        drop=True
    )
    if (
        reference["target_supported"].isna().any()
        or not reference["target_supported"].isin([True, False]).all()
    ):
        raise ValueError("Reference vocabulary support must be an explicit boolean.")
    _validate_intervals(reference, duration_s, require_full=True)
    _validate_intervals(predicted, duration_s, require_full=True)
    totals = dict(
        duration_s=float(duration_s),
        supported_duration_s=0.0,
        correct_duration_s=0.0,
        accepted_supported_duration_s=0.0,
        unsupported_duration_s=0.0,
        rejected_unsupported_duration_s=0.0,
        predicted_known_duration_s=0.0,
    )
    # Prediction coverage describes all audio, including sub-millisecond rounding tails
    # outside the reference annotations; recognition still scores annotated overlaps.
    totals["predicted_known_duration_s"] = sum(
        max(0.0, min(row.end_s, duration_s) - row.start_s)
        for row in predicted.itertuples()
        if row.chord != "unknown"
    )
    # A two-pointer intersection scores exact interval overlaps, not sampled timestamps.
    i = j = 0
    while i < len(reference) and j < len(predicted):
        ref, pred = reference.iloc[i], predicted.iloc[j]
        overlap = max(
            0.0, min(ref.end_s, pred.end_s, duration_s) - max(ref.start_s, pred.start_s)
        )
        supported, accepted = bool(ref.target_supported), pred.chord != "unknown"
        if supported:
            totals["supported_duration_s"] += overlap
            totals["accepted_supported_duration_s"] += overlap * accepted
            totals["correct_duration_s"] += overlap * (pred.chord == ref.target_chord)
        else:
            totals["unsupported_duration_s"] += overlap
            totals["rejected_unsupported_duration_s"] += overlap * (not accepted)
        if ref.end_s <= pred.end_s:
            i += 1
        else:
            j += 1
    # Supported inversions share their target. Unsupported originals stay distinct.
    labels = [
        (
            str(row.target_chord)
            if row.target_supported
            else f"unsupported:{row.chord_label}"
        )
        for row in reference.itertuples()
    ]
    reference_changes = reference.start_s.to_numpy()[1:][
        np.array(labels[1:]) != np.array(labels[:-1])
    ]
    predicted_changes = predicted.start_s.to_numpy()[1:][
        predicted.chord.to_numpy()[1:] != predicted.chord.to_numpy()[:-1]
    ]
    boundaries = boundary_metrics(reference_changes, predicted_changes, tolerance_s)
    totals.update(
        {
            key: boundaries[key]
            for key in [
                "matched_boundaries",
                "reference_boundaries",
                "predicted_boundaries",
            ]
        }
    )
    totals["matched_error_sum_s"] = (
        boundaries["matched_mean_error_s"] or 0.0
    ) * boundaries["matched_boundaries"]
    return {**totals, **rates_from_totals(totals), "tolerance_s": tolerance_s}


def rates_from_totals(totals):
    """Make denominators explicit: supported duration, accepted duration, or all audio."""
    precision = (
        _ratio(totals["matched_boundaries"], totals["predicted_boundaries"]) or 0.0
    )
    recall = _ratio(totals["matched_boundaries"], totals["reference_boundaries"]) or 0.0
    return {
        "supported_time_accuracy": _ratio(
            totals["correct_duration_s"], totals["supported_duration_s"]
        ),
        "supported_prediction_coverage": _ratio(
            totals["accepted_supported_duration_s"], totals["supported_duration_s"]
        ),
        "accepted_supported_accuracy": _ratio(
            totals["correct_duration_s"], totals["accepted_supported_duration_s"]
        ),
        "reference_vocabulary_coverage": _ratio(
            totals["supported_duration_s"], totals["duration_s"]
        ),
        "prediction_coverage": _ratio(
            totals["predicted_known_duration_s"], totals["duration_s"]
        ),
        "unsupported_rejection_rate": _ratio(
            totals["rejected_unsupported_duration_s"], totals["unsupported_duration_s"]
        ),
        "boundary_precision": precision,
        "boundary_recall": recall,
        "boundary_f1": (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        ),
        "matched_mean_error_s": _ratio(
            totals["matched_error_sum_s"], totals["matched_boundaries"]
        ),
    }


def aggregate_temporal_metrics(records):
    """Sum durations and matches first; never average per-recording percentages."""
    columns = [
        "duration_s",
        "supported_duration_s",
        "correct_duration_s",
        "accepted_supported_duration_s",
        "unsupported_duration_s",
        "rejected_unsupported_duration_s",
        "predicted_known_duration_s",
        "matched_boundaries",
        "reference_boundaries",
        "predicted_boundaries",
        "matched_error_sum_s",
    ]
    totals = {column: float(records[column].sum()) for column in columns}
    return {**totals, **rates_from_totals(totals), "recordings": int(len(records))}
