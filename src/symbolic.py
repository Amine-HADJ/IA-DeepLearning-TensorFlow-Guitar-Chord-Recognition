"""Explicit chord interval templates: a baseline, not a trained neural model."""

import numpy as np
import pandas as pd

from .features import sequence_features

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
CHORD_INTERVALS = {
    "maj": [0, 4, 7], "min": [0, 3, 7], "7": [0, 4, 7, 10],
    "maj7": [0, 4, 7, 11], "min7": [0, 3, 7, 10],
    "maj6": [0, 4, 7, 9], "min6": [0, 3, 7, 9],
    "dim": [0, 3, 6], "hdim7": [0, 3, 6, 10],
    "sus2": [0, 2, 7], "sus4": [0, 5, 7], "5": [0, 7],
}


def chord_templates(qualities=("maj", "min")):
    templates, names = [], []
    for root, note in enumerate(NOTE_NAMES):
        for quality in qualities:
            vector = np.zeros(12)
            vector[(root + np.array(CHORD_INTERVALS[quality])) % 12] = 1
            templates.append(vector / np.linalg.norm(vector))
            names.append(f"{note}:{quality}")
    return np.stack(templates), names


def label_estimated_segments(chroma, times_s, boundaries_s, qualities=("maj", "min"),
                             min_similarity=.6, min_margin=.03):
    """Score chord templates on estimated regions; cosine scores are not probabilities."""
    templates, names = chord_templates(qualities)
    rows = []
    for start, end in zip(boundaries_s[:-1], boundaries_s[1:]):
        mask = (times_s >= start) & (times_s < end)
        profile = chroma[:, mask].mean(axis=1) if mask.any() else np.zeros(12)
        norm = np.linalg.norm(profile)
        scores = templates @ (profile / max(norm, 1e-8))
        order = np.argsort(scores)
        index = order[-1]
        margin = scores[index] - scores[order[-2]]
        accepted = norm > 1e-8 and scores[index] >= min_similarity and margin >= min_margin
        rows.append({
            "start_s": start, "end_s": end,
            "chord": names[index] if accepted else "unknown",
            "candidate": names[index], "cosine_similarity": scores[index],
            "margin": margin,
        })
    return pd.DataFrame(rows)


def explain_chord(label):
    root, quality = label.split(":", 1)
    intervals = CHORD_INTERVALS[quality]
    root_index = NOTE_NAMES.index(root)
    return {"chord": label, "intervals_semitones": intervals,
            "notes": [NOTE_NAMES[(root_index + value) % 12] for value in intervals]}


def predict_clip_chords(waveforms, class_names, sample_rate=22050):
    """Classify fixed clips against the same vocabulary as the neural baseline."""
    templates, template_names = chord_templates()
    template_by_name = dict(zip(template_names, templates))
    selected = np.stack([template_by_name[name] for name in class_names])
    profiles = np.stack([
        sequence_features(waveform, sample_rate)["chroma"].mean(axis=1)
        for waveform in waveforms
    ])
    profiles /= np.maximum(np.linalg.norm(profiles, axis=1, keepdims=True), 1e-8)
    scores = profiles @ selected.T
    return scores.argmax(axis=1), scores.max(axis=1)
