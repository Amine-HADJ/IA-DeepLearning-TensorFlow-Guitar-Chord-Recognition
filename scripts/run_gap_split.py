"""Gap filling x boundary position study on validation (guitarist 03) only.

Follow-up of run_gap_filling.py. Pre-declared before looking at these results:

Fixed: the three 1 s gain/noise CNNs (seeds 42/7/21) and the part-9 deployment
decoder (0.2 s step, 3-window smoothing, score >= 0.6, margin >= 0.1).
Varied: maximum filled gap X in {0.2, 0.4, 0.6, 0.8} s, and where the single
boundary goes in a gap between two different chords: "start" (gap given to the
next chord), "middle", "end" (previous chord lasts until the next one is first
decoded). X = 0 is the unfilled reference.
Selection (all on the mean over seeds): best boundary F1 subject to the part-9
guardrails: supported-time accuracy >= 0.80, supported coverage >= 0.85,
unsupported-chord rejection >= 0.15. Per-seed guardrail passes are reported.
Run from the repository root:

    python scripts/run_gap_split.py [--no-wandb]
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402

from src.config import MODELS_DIR  # noqa: E402
from src.gap_filling import fill_short_unknown, SPLIT_POSITIONS  # noqa: E402
from src.inference import decode_windows  # noqa: E402
from src.prediction_cache import load_or_predict_windows  # noqa: E402
from src.temporal_metrics import score_timeline, aggregate_temporal_metrics  # noqa: E402
from src.temporal_search import DECODING_MODES  # noqa: E402
from src.tracking import experiment_run, log_experiment_tables  # noqa: E402
from run_cnn_gru import prepare_data, DECODER_STEP_S, DECODER_MODE  # noqa: E402
from run_gap_filling import transition_counts  # noqa: E402

GAPS_S = (0.2, 0.4, 0.6, 0.8)
GUARDRAILS = {
    "supported_time_accuracy": 0.80,
    "supported_prediction_coverage": 0.85,
    "unsupported_rejection_rate": 0.15,
}
METRICS = [
    "supported_time_accuracy",
    "supported_prediction_coverage",
    "accepted_supported_accuracy",
    "unsupported_rejection_rate",
    "boundary_precision",
    "boundary_recall",
    "boundary_f1",
    "predicted_boundaries",
    "reference_boundaries",
]
CHARTS = {
    "boundary_f1": "F1 des frontieres",
    "boundary_precision": "Precision des frontieres",
    "boundary_recall": "Rappel des frontieres",
    "supported_time_accuracy": "Justesse sur les accords connus",
    "unsupported_rejection_rate": "Rejet des accords hors vocabulaire",
    "predicted_boundaries": "Changements annonces (330 vrais)",
}


def configurations():
    yield "reference", 0.0
    for split in SPLIT_POSITIONS:
        for gap in GAPS_S:
            yield split, gap


def passes(row, suffix=""):
    return all(row[f"{metric}{suffix}"] >= limit for metric, limit in GUARDRAILS.items())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    import tensorflow as tf

    output_dir = MODELS_DIR / "gap_split"
    output_dir.mkdir(parents=True, exist_ok=True)
    models = pd.read_csv(MODELS_DIR / "cnn_gru" / "architecture_results.csv").query(
        "architecture == 'cnn'"
    )
    if sorted(models["seed"]) != [7, 21, 42]:
        raise ValueError("Expected the three CNN seeds from run_cnn_gru.py.")
    *_, validation_sequences = prepare_data()
    decoder = DECODING_MODES[DECODER_MODE]

    records = []
    for candidate in models.to_dict("records"):
        model = tf.keras.models.load_model(candidate["model_path"], compile=False)
        config = json.loads(Path(candidate["config_path"]).read_text())
        digest = hashlib.sha256(Path(candidate["model_path"]).read_bytes()).hexdigest()
        cache_dir = MODELS_DIR / "smoothing" / candidate["name"] / "windows"
        for recording_id, reference in validation_sequences.groupby("recording_id", sort=True):
            reference = reference.sort_values("start_s")
            windows, probabilities, duration, _ = load_or_predict_windows(
                model, Path(reference["microphone_path"].iloc[0]), config, digest,
                cache_dir, recording_id, DECODER_STEP_S,
            )
            decoded = decode_windows(
                windows, probabilities, duration, config["classes"], **decoder
            )
            for split, gap in configurations():
                predicted = fill_short_unknown(
                    decoded, gap, split="middle" if split == "reference" else split
                )
                chord_to_chord, with_unknown = transition_counts(predicted)
                records.append(
                    {
                        "seed": candidate["seed"],
                        "split": split,
                        "max_gap_s": gap,
                        "recording_id": recording_id,
                        "chord_to_chord_changes": chord_to_chord,
                        "unknown_transitions": with_unknown,
                        **score_timeline(reference, predicted, duration),
                    }
                )

    records = pd.DataFrame(records)
    per_run = []
    for (seed, split, gap), frame in records.groupby(["seed", "split", "max_gap_s"]):
        aggregate = aggregate_temporal_metrics(frame)
        row = {"seed": seed, "split": split, "max_gap_s": gap,
               **{m: aggregate[m] for m in METRICS}}
        row["passes_guardrails"] = passes(row)
        per_run.append(row)
    per_run = pd.DataFrame(per_run)
    summary = (
        per_run.drop(columns=["seed", "passes_guardrails"])
        .groupby(["split", "max_gap_s"])
        .agg(["mean", "std"])
    )
    flat = summary.copy()
    flat.columns = [f"{metric}_{stat}" for metric, stat in flat.columns]
    flat = flat.reset_index()
    flat["seeds_passing"] = [
        int(per_run.query("split == @s and max_gap_s == @g")["passes_guardrails"].sum())
        for s, g in zip(flat["split"], flat["max_gap_s"])
    ]
    flat["meets_guardrails"] = [passes(row, "_mean") for row in flat.to_dict("records")]
    eligible = flat[flat["meets_guardrails"]]
    selected = eligible.sort_values(
        ["boundary_f1_mean", "supported_time_accuracy_mean"], ascending=False
    ).iloc[0]
    selection = {
        "selected_split": selected["split"],
        "selected_max_gap_s": float(selected["max_gap_s"]),
        "selected_boundary_f1_mean": float(selected["boundary_f1_mean"]),
        "seeds_passing_guardrails": int(selected["seeds_passing"]),
        "rule": "max mean boundary_f1 subject to mean guardrails",
        "guardrails": GUARDRAILS,
        "decoder": {"step_s": DECODER_STEP_S, **decoder},
        "split_evaluated": "validation (guitarist 03)",
        "test_evaluated": False,
    }
    records.to_csv(output_dir / "gap_split_per_recording.csv", index=False)
    per_run.to_csv(output_dir / "gap_split_per_run.csv", index=False)
    flat.to_csv(output_dir / "gap_split_summary.csv", index=False)
    (output_dir / "gap_split_selection.json").write_text(json.dumps(selection, indent=2))

    pd.set_option("display.width", 260)
    show = ["split", "max_gap_s", "boundary_f1_mean", "boundary_f1_std",
            "boundary_precision_mean", "boundary_recall_mean",
            "supported_time_accuracy_mean", "supported_prediction_coverage_mean",
            "unsupported_rejection_rate_mean", "predicted_boundaries_mean",
            "seeds_passing", "meets_guardrails"]
    print("\nMean over seeds 42/7/21 (validation, guitarist 03):")
    print(flat[show].round(3).to_string(index=False))
    print("\nSelection:", json.dumps(selection))

    with experiment_run(
        "cnn-gap-split-validation",
        {
            "split_evaluated": "validation (guitarist 03)",
            "models": list(models["name"]),
            "decoder": {"step_s": DECODER_STEP_S, **decoder},
            "max_gap_s": list(GAPS_S),
            "split_positions": list(SPLIT_POSITIONS),
            "guardrails": GUARDRAILS,
            "selection_rule": selection["rule"],
        },
        enabled=not args.no_wandb,
        job_type="evaluation",
    ) as run:
        if run is not None:
            import wandb

            reference = flat.query("split == 'reference'").iloc[0]
            xs = [0.0, *GAPS_S]
            for metric, title in CHARTS.items():
                ys = [
                    [reference[f"{metric}_mean"]]
                    + list(flat.query("split == @s").sort_values("max_gap_s")[f"{metric}_mean"])
                    for s in SPLIT_POSITIONS
                ]
                run.log({f"charts/{metric}": wandb.plot.line_series(
                    xs=xs, ys=ys, keys=[f"coupe {s}" for s in SPLIT_POSITIONS],
                    title=f"{title} selon le trou max comble (s)", xname="trou max comble (s)",
                )})
            run.summary.update(selection)
        log_experiment_tables(
            run,
            {"validation/gap_split_summary": flat, "validation/gap_split_per_run": per_run},
            [
                output_dir / "gap_split_per_run.csv",
                output_dir / "gap_split_summary.csv",
                output_dir / "gap_split_selection.json",
            ],
            artifact_name="cnn-gap-split-validation",
        )
        if run is not None:
            print("\nW&B:", run.url)


if __name__ == "__main__":
    main()
