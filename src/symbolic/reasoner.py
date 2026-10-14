"""Python bridge to the Prolog chord knowledge base (chords.pl).

The neural network says which notes are sounding; this module asks Prolog
which chord those notes form, ranks the candidates and explains the answer
in terms of intervals.

Run from the repository root to evaluate the rules on the *true* notes of
GuitarSet (the "oracle" experiment, no neural network involved):

    python -m src.symbolic.reasoner
"""

from __future__ import annotations

import json

import numpy as np
from pyswip import Prolog

from src.config import CACHE_DIR, PITCH_CLASSES, RUNS_DIR, SYMBOLIC_DIR

KNOWLEDGE_BASE = SYMBOLIC_DIR / "chords.pl"
ORACLE_PREDICTIONS_CSV = CACHE_DIR / "oracle_predictions.csv"
ORACLE_SCORES_JSON = RUNS_DIR / "oracle_symbolic_scores.json"


class ChordReasoner:
    """Names chords from pitch classes using the Prolog knowledge base."""

    def __init__(self, knowledge_base=KNOWLEDGE_BASE):
        self.prolog = Prolog()
        # as_posix() + forward slashes: Prolog-friendly path, even with spaces or '&'.
        self.prolog.consult(knowledge_base.as_posix())

        # Read the static facts once; reasoning queries still go through Prolog.
        self.chord_types = {}  # type id -> (harte quality, description, rank)
        for rank, fact in enumerate(self.prolog.query("chord_type(T, Q, _, _, D)")):
            self.chord_types[str(fact["T"])] = (str(fact["Q"]), str(fact["D"]), rank)
        self.interval_names = {
            int(f["I"]): str(f["N"]) for f in self.prolog.query("interval(I, N, _)")
        }

    # -- core query ---------------------------------------------------------

    def candidates(self, pitch_classes, bass: int, top_k: int = 5) -> list[dict]:
        """Ranked chord candidates for a set of pitch classes (0 = C ... 11 = B).

        Ranking: Prolog score (higher is better), then root in the bass, then
        the simpler / more common chord type (order of chord_type facts).
        """
        notes = sorted({int(pc) for pc in pitch_classes})
        if not notes:
            return []
        bass = int(bass) if bass in notes else notes[0]
        query = (f"candidate({notes}, {bass}, Root, Type, Matched, Missing, Extra, Score), "
                 f"harte_label(Root, Type, {bass}, Label)")
        found = []
        for sol in self.prolog.query(query):
            chord_type = str(sol["Type"])
            quality, description, rank = self.chord_types[chord_type]
            found.append({
                "label": str(sol["Label"]),
                "root": int(sol["Root"]),
                "type": chord_type,
                "quality": quality,
                "description": description,
                "matched": [int(i) for i in sol["Matched"]],
                "missing": [int(i) for i in sol["Missing"]],
                "extra": [int(i) for i in sol["Extra"]],
                "score": int(sol["Score"]),
                "bass": bass,
                "_rank": rank,
            })
        found.sort(key=lambda c: (-c["score"], c["root"] != bass, c["_rank"]))
        return found[:top_k]

    def name(self, pitch_classes, bass: int) -> str:
        """Best chord label in Harte/mir_eval syntax ('N' when no note is heard)."""
        best = self.candidates(pitch_classes, bass, top_k=1)
        return best[0]["label"] if best else "N"

    # -- explanations -------------------------------------------------------

    def explain(self, candidate: dict) -> str:
        """Human-readable justification of one candidate, interval by interval."""
        root = candidate["root"]

        def note(interval):
            return PITCH_CLASSES[(root + interval) % 12]

        lines = [f"{candidate['label']} - {candidate['description']}"]
        for interval in sorted(candidate["matched"]):
            lines.append(f"  heard   {note(interval):<2}  = {self.interval_names[interval]}")
        for interval in sorted(candidate["missing"]):
            lines.append(f"  omitted {note(interval):<2}  = {self.interval_names[interval]} "
                         f"(commonly left out on guitar)")
        for interval in sorted(candidate["extra"]):
            lines.append(f"  extra   {note(interval):<2}  = {self.interval_names[interval]} "
                         f"(not part of this chord)")
        if candidate["bass"] != root:
            bass_interval = (candidate["bass"] - root) % 12
            lines.append(f"  bass is {PITCH_CLASSES[candidate['bass']]} "
                         f"({self.interval_names[bass_interval]}): inversion")
        lines.append(f"  score {candidate['score']}")
        return "\n".join(lines)

    # -- from network outputs ------------------------------------------------

    @staticmethod
    def notes_from_probabilities(pc_probs, bass_probs, threshold: float = 0.5):
        """Turn network outputs into (pitch classes, bass) for the rules.

        A pitch class is "heard" when its probability reaches `threshold`.
        The bass is the most probable bass class *among the heard notes*, so
        the two network outputs can never contradict each other.
        """
        pc_probs, bass_probs = np.asarray(pc_probs), np.asarray(bass_probs)
        heard = np.flatnonzero(pc_probs >= threshold)
        if len(heard) == 0:
            return [], -1
        bass = int(heard[np.argmax(bass_probs[heard])])
        return heard.tolist(), bass


# ---------------------------------------------------------------------------
# Oracle experiment: rules applied to the annotated (true) notes
# ---------------------------------------------------------------------------

def run_oracle() -> None:
    from src.data import PC_COLUMNS, load_window_index
    from src.evaluate import chord_scores, scores_table

    table = load_window_index()
    reasoner = ChordReasoner()

    pcs = table[PC_COLUMNS].to_numpy()
    table["n_pitch_classes"] = pcs.sum(axis=1)
    table["oracle_label"] = [
        reasoner.name(np.flatnonzero(row), bass) for row, bass in zip(pcs, table["bass_pc"])
    ]

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(ORACLE_PREDICTIONS_CSV, index=False)

    # Windows with a chord to name: some notes heard and a performed label exists.
    named = table[(table["n_pitch_classes"] > 0) & (table["performed_label"] != "N")]
    results = {
        "vs_performed": chord_scores(named["performed_label"], named["oracle_label"]),
        "vs_leadsheet": chord_scores(named["leadsheet_label"], named["oracle_label"],
                                     levels=("root", "majmin")),
        "vs_performed_by_n_pitch_classes": {},
    }
    groups = named["n_pitch_classes"].clip(upper=5)
    for n, group in named.groupby(groups):
        key = f"{n}+" if n == 5 else str(n)
        results["vs_performed_by_n_pitch_classes"][key] = {
            "windows": len(group),
            **{lvl: s["accuracy"] for lvl, s in
               chord_scores(group["performed_label"], group["oracle_label"]).items()},
        }

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    ORACLE_SCORES_JSON.write_text(json.dumps(results, indent=2))

    print(f"Windows evaluated: {len(named)} of {len(table)}")
    print("\nOracle rules vs performed labels:")
    print(scores_table(results["vs_performed"]).round(3).to_string())
    print("\nOracle rules vs lead-sheet labels:")
    print(scores_table(results["vs_leadsheet"]).round(3).to_string())
    print("\nAccuracy by number of distinct notes heard:")
    import pandas as pd
    print(pd.DataFrame(results["vs_performed_by_n_pitch_classes"]).T.round(3).to_string())
    print(f"\nSaved {ORACLE_PREDICTIONS_CSV} and {ORACLE_SCORES_JSON}")


if __name__ == "__main__":
    run_oracle()
