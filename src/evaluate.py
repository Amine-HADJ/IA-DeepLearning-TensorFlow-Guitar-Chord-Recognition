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
