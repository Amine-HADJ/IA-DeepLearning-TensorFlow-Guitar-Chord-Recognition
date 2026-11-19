"""Heuristic harmonic change detection and boundary evaluation."""

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks


def detect_chroma_boundaries(
    chroma, times_s, duration_s, lag_s=0.15, min_gap_s=0.3, prominence=0.08
):
    """Find peaks in chroma novelty; these are estimates, not chord labels."""
    if chroma.shape[1] != len(times_s) or len(times_s) < 2 or duration_s <= 0:
        raise ValueError("Invalid chroma timeline.")
    frame_s = float(np.median(np.diff(times_s)))
    lag = max(1, round(lag_s / frame_s))
    if lag >= chroma.shape[1]:
        return np.array([0.0, duration_s]), np.zeros(len(times_s))
    vectors = chroma / np.maximum(np.linalg.norm(chroma, axis=0, keepdims=True), 1e-8)
    novelty = np.zeros(chroma.shape[1])
    novelty[lag:] = np.clip(
        1 - np.sum(vectors[:, lag:] * vectors[:, :-lag], axis=0), 0, 1
    )
    novelty = uniform_filter1d(novelty, size=3)
    peaks, _ = find_peaks(
        novelty,
        distance=max(1, round(min_gap_s / frame_s)),
        prominence=prominence,
    )
    # The lagged comparison describes a change between two frame positions.
    estimates = np.clip(times_s[peaks] - lag * frame_s / 2, 0, duration_s)
    estimates = estimates[
        (estimates >= min_gap_s) & (estimates <= duration_s - min_gap_s)
    ]
    return np.unique(np.r_[0.0, estimates, duration_s]), novelty


def boundary_metrics(reference_s, predicted_s, tolerance_s=0.2):
    """Maximum one-to-one matching of internal boundaries within tolerance."""
    reference = np.sort(np.asarray(reference_s, dtype=float))
    predicted = np.sort(np.asarray(predicted_s, dtype=float))
    if tolerance_s < 0:
        raise ValueError("Boundary tolerance must be non-negative.")
    i = j = matches = 0
    errors = []
    while i < len(reference) and j < len(predicted):
        difference = predicted[j] - reference[i]
        if abs(difference) <= tolerance_s:
            matches += 1
            errors.append(abs(difference))
            i += 1
            j += 1
        elif difference < 0:
            j += 1
        else:
            i += 1
    precision = matches / len(predicted) if len(predicted) else 0.0
    recall = matches / len(reference) if len(reference) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "boundary_precision": precision,
        "boundary_recall": recall,
        "boundary_f1": f1,
        "matched_boundaries": matches,
        "reference_boundaries": len(reference),
        "predicted_boundaries": len(predicted),
        "matched_mean_error_s": float(np.mean(errors)) if errors else None,
        "tolerance_s": tolerance_s,
    }


def probabilities_to_timeline(
    probabilities,
    centers_s,
    duration_s,
    class_names,
    min_score=0.6,
    min_margin=0.1,
    smoothing_frames=3,
    active_mask=None,
):
    """Group local predictions into a complete timeline, including unknown regions."""
    if (
        not np.isfinite([duration_s, min_score, min_margin]).all()
        or duration_s <= 0
        or not 0 <= min_score <= 1
        or not 0 <= min_margin <= 1
        or not isinstance(smoothing_frames, (int, np.integer))
        or smoothing_frames < 1
    ):
        raise ValueError("Invalid timeline thresholds, duration, or smoothing size.")
    scores = np.asarray(probabilities, dtype=float)
    centers = np.asarray(centers_s, dtype=float)
    if scores.ndim != 2 or scores.shape != (len(centers), len(class_names)):
        raise ValueError("Prediction shape does not match timestamps/classes.")
    if len(centers) == 0 or len(class_names) < 2 or not np.isfinite(scores).all():
        raise ValueError("Predictions must be finite and non-empty.")
    if (
        not np.isfinite(centers).all()
        or np.any(np.diff(centers) <= 0)
        or centers[0] < 0
        or centers[-1] > duration_s
    ):
        raise ValueError(
            "Window centers must be strictly ordered inside the recording."
        )
    if np.any(scores < 0) or not np.allclose(scores.sum(axis=1), 1, atol=1e-4):
        raise ValueError("Expected softmax probabilities, not logits.")
    scores = uniform_filter1d(scores, size=max(1, smoothing_frames), axis=0)
    best = scores.argmax(axis=1)
    ordered = np.sort(scores, axis=1)
    accepted = (ordered[:, -1] >= min_score) & (
        ordered[:, -1] - ordered[:, -2] >= min_margin
    )
    if active_mask is None:
        active_mask = np.ones(len(centers), dtype=bool)
    active_mask = np.asarray(active_mask, dtype=bool)
    if active_mask.shape != (len(centers),):
        raise ValueError("Activity mask and prediction timestamps are not aligned.")
    accepted &= active_mask
    labels = np.array(
        [
            class_names[index] if keep else "unknown"
            for index, keep in zip(best, accepted)
        ]
    )
    edges = np.r_[0.0, (centers[:-1] + centers[1:]) / 2, duration_s]
    top_scores = np.where(active_mask, ordered[:, -1], 0.0)
    cell_durations = np.diff(edges)
    changes = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
    return pd.DataFrame(
        [
            {
                "start_s": edges[start],
                "end_s": edges[end],
                "chord": labels[start],
                "score": float(
                    np.average(top_scores[start:end], weights=cell_durations[start:end])
                ),
            }
            for start, end in zip(changes[:-1], changes[1:])
        ]
    )
