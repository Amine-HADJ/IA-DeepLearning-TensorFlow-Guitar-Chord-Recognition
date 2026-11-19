"""Explicit musical knowledge, harmonic veto rules, and transparent score fusion."""

import numpy as np
from scipy.special import softmax

from .symbolic import NOTE_NAMES, chord_templates, explain_chord


def score_musical_profiles(profiles, class_names, temperature=0.05):
    """Compare chroma to theoretical triads; normalized affinities are not calibrated probabilities."""
    profiles = np.asarray(profiles, dtype=float)
    if (
        profiles.ndim != 2
        or profiles.shape[1] != 12
        or not np.isfinite(profiles).all()
        or np.any(profiles < 0)
    ):
        raise ValueError(
            "Expected finite, non-negative 12-dimensional chroma profiles."
        )
    if (
        not np.isfinite(temperature)
        or temperature <= 0
        or len(set(class_names)) != len(class_names)
    ):
        raise ValueError("Invalid affinity temperature or duplicate class names.")
    templates, names = chord_templates()
    by_name = dict(zip(names, templates))
    if not set(class_names) <= set(by_name):
        raise ValueError("This comparison accepts canonical major/minor triads only.")
    selected = np.stack([by_name[name] for name in class_names])
    normalized = profiles / np.maximum(
        np.linalg.norm(profiles, axis=1, keepdims=True), 1e-8
    )
    cosine = normalized @ selected.T
    return cosine, softmax(cosine / temperature, axis=1)


def combine_evidence(
    neural_probabilities, rule_affinities, cosine_scores, alpha=0.25, min_cosine=0.6
):
    """If a rule-assisted hypothesis has insufficient harmonic support, veto it."""
    neural, symbolic = np.asarray(neural_probabilities), np.asarray(rule_affinities)
    cosine = np.asarray(cosine_scores)
    if (
        neural.ndim != 2
        or neural.shape != symbolic.shape
        or cosine.shape != neural.shape
        or neural.shape[1] < 2
        or not np.isfinite([alpha, min_cosine]).all()
        or not 0 <= alpha <= 1
        or not 0 <= min_cosine <= 1
    ):
        raise ValueError("Incompatible evidence matrices or fusion settings.")
    for matrix in [neural, symbolic]:
        if (
            not np.isfinite(matrix).all()
            or np.any(matrix < 0)
            or not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-4)
        ):
            raise ValueError("Expected normalized non-negative decision weights.")
    if not np.isfinite(cosine).all():
        raise ValueError("Cosine evidence must be finite.")
    weights = neural.copy() if alpha == 0 else (1 - alpha) * neural + alpha * symbolic
    candidate = weights.argmax(axis=1)
    support = cosine[np.arange(len(weights)), candidate]
    allowed = np.ones(len(weights), dtype=bool) if alpha == 0 else support >= min_cosine
    return weights, allowed


def explain_window(
    profile, neural_scores, affinities, cosine, class_names, alpha=0.25, min_cosine=0.6
):
    """Explain a hypothesis from rules; never claim that theoretical notes were transcribed."""
    weights, allowed = combine_evidence(
        neural_scores[None], affinities[None], cosine[None], alpha, min_cosine
    )
    chosen, neural, symbolic = (
        int(weights.argmax()),
        int(neural_scores.argmax()),
        int(affinities.argmax()),
    )
    theory = explain_chord(class_names[chosen])
    profile = np.asarray(profile, dtype=float)
    expected_mass = sum(
        profile[NOTE_NAMES.index(note)] for note in theory["notes"]
    ) / max(float(profile.sum()), 1e-8)
    return {
        "relative_chroma_mass_on_theoretical_notes": float(expected_mass),
        "cnn_candidate": class_names[neural],
        "symbolic_candidate": class_names[symbolic],
        "fused_candidate": class_names[chosen],
        "theoretical_notes": ", ".join(theory["notes"]),
        "intervals_semitones": str(theory["intervals_semitones"]),
        "cosine_support": float(cosine[chosen]),
        "alpha": alpha,
        "harmonic_veto": not bool(allowed[0]),
        "decision_rule": (
            "insufficient_harmonic_support"
            if not allowed[0]
            else (
                "cnn_and_rules_agree" if neural == symbolic else "weighted_disagreement"
            )
        ),
        "note_claim": "theoretical chord composition, not acoustic note transcription",
    }
