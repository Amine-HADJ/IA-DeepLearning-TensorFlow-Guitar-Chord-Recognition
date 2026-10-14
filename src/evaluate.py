"""Evaluation helpers shared by the symbolic, neural and hybrid experiments."""

from __future__ import annotations

import mir_eval
import numpy as np

# Standard chord-comparison levels from mir_eval (as used in MIREX evaluations):
#   root     - same root note
#   majmin   - same root and same major/minor family (other chord types ignored)
#   sevenths - same root, family and seventh (maj, min, 7, maj7, min7 only)
#   tetrads  - same first four chord notes (root, third, fifth, seventh/sixth)
#   mirex    - at least three notes in common (same harmonic content, any root)
CHORD_LEVELS = ("root", "majmin", "sevenths", "tetrads", "mirex")


def chord_scores(references, estimates, levels=CHORD_LEVELS) -> dict:
    """Accuracy of estimated chord labels at several levels of detail.

    mir_eval marks pairs that a level cannot judge with -1 (for example a sus2
    reference at the "majmin" level); those pairs are left out of that level's
    accuracy, and the number of judged pairs is reported alongside.
    """
    references, estimates = list(references), list(estimates)
    results = {}
    for level in levels:
        comparison = getattr(mir_eval.chord, level)(references, estimates)
        judged = comparison >= 0
        results[level] = {
            "accuracy": float(comparison[judged].mean()) if judged.any() else float("nan"),
            "n": int(judged.sum()),
        }
    return results


def scores_table(results: dict):
    """Turn chord_scores() output into a small pandas table (one row per level)."""
    import pandas as pd
    return pd.DataFrame(results).T.astype({"n": int})


# ---------------------------------------------------------------------------
# Note-model evaluation (neural network alone, then network + Prolog rules)
# ---------------------------------------------------------------------------

def predict_notes(model, features, batch_size: int = 256):
    """Run a note model on CQT windows (n, bins, frames) -> (note probs, bass probs)."""
    x = np.asarray(features, dtype=np.float32)[..., np.newaxis]
    out = model.predict(x, batch_size=batch_size, verbose=0)
    return out["notes"], out["bass"]


def note_metrics(true_notes, prob_notes, true_bass, prob_bass, threshold: float = 0.5) -> dict:
    """Frame-level note detection quality.

    f1_micro   : F1 over every (window, note) decision, dominated by frequent notes
    f1_macro   : mean of the 12 per-note F1 scores (every note counts equally)
    exact_match: share of windows where all 12 decisions are right
    bass_acc   : bass accuracy on windows that contain at least one note
    """
    from sklearn.metrics import f1_score, precision_score, recall_score

    predicted = (np.asarray(prob_notes) >= threshold).astype(int)
    true_notes = np.asarray(true_notes).astype(int)
    has_bass = np.asarray(true_bass) >= 0
    return {
        "f1_micro": float(f1_score(true_notes, predicted, average="micro", zero_division=0)),
        "f1_macro": float(f1_score(true_notes, predicted, average="macro", zero_division=0)),
        "precision": float(precision_score(true_notes, predicted, average="micro", zero_division=0)),
        "recall": float(recall_score(true_notes, predicted, average="micro", zero_division=0)),
        "exact_match": float((predicted == true_notes).all(axis=1).mean()),
        "bass_acc": float((np.argmax(prob_bass, axis=1)[has_bass] == np.asarray(true_bass)[has_bass]).mean()),
    }


def chord_names(reasoner, prob_notes, prob_bass, threshold: float = 0.5) -> list[str]:
    """Network outputs -> heard notes -> chord label via the Prolog rules."""
    labels = []
    for p_notes, p_bass in zip(prob_notes, prob_bass):
        heard, bass = reasoner.notes_from_probabilities(p_notes, p_bass, threshold)
        labels.append(reasoner.name(heard, bass))
    return labels


def evaluate_note_model(model, split: str = "val", source: str = "mix",
                        threshold: float = 0.5, reasoner=None) -> dict:
    """Full evaluation of a note model on one split and audio source.

    Returns the note metrics and the chord scores of "network + rules" next to
    the oracle (rules on the true notes) on exactly the same windows, so the
    gap between the two is the cost of imperfect note detection.
    """
    from src.data import PC_COLUMNS
    from src.features import load_split
    from src.symbolic.reasoner import ChordReasoner

    features, true_notes, true_bass, table = load_split(split, sources=(source,))
    prob_notes, prob_bass = predict_notes(model, features)
    results = {"split": split, "source": source, "threshold": threshold,
               "notes": note_metrics(true_notes, prob_notes, true_bass, prob_bass, threshold)}

    reasoner = reasoner or ChordReasoner()
    predicted = chord_names(reasoner, prob_notes, prob_bass, threshold)
    oracle = [reasoner.name(np.flatnonzero(row), b)
              for row, b in zip(table[PC_COLUMNS].to_numpy(), table["bass_pc"])]
    # Same windows as the oracle experiment: some true notes and a performed label.
    keep = (table[PC_COLUMNS].sum(axis=1) > 0).to_numpy() & (table["performed_label"] != "N").to_numpy()
    refs = table["performed_label"].to_numpy()[keep]
    results["chords_network_rules"] = chord_scores(refs, np.asarray(predicted)[keep])
    results["chords_oracle_rules"] = chord_scores(refs, np.asarray(oracle)[keep])
    results["n_windows_chords"] = int(keep.sum())
    return results
