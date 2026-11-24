"""Short unknown-gap filling study on validation (guitarist 03) only.

Fixed: the three 1 s gain/noise CNNs (seeds 42/7/21) and the part-9 deployment
decoder (0.2 s step, 3-window smoothing, score >= 0.6, margin >= 0.1).
Varied: maximum filled gap X in {0 (reference), 0.2, 0.4, 0.6, 0.8} s.
Rule: same chord on both sides -> fill; different chords -> split at midpoint.
Selection: best mean boundary F1 with mean supported-time accuracy >= 80 %;
unsupported-chord rejection is reported to check it does not collapse.
Run from the repository root:

    python scripts/run_gap_filling.py [--no-wandb]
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
from src.gap_filling import fill_short_unknown  # noqa: E402
from src.inference import decode_windows  # noqa: E402
from src.prediction_cache import load_or_predict_windows  # noqa: E402
from src.temporal_metrics import score_timeline, aggregate_temporal_metrics  # noqa: E402
from src.temporal_search import DECODING_MODES  # noqa: E402
from src.tracking import experiment_run, log_experiment_tables  # noqa: E402
from run_cnn_gru import prepare_data, DECODER_STEP_S, DECODER_MODE  # noqa: E402

GAPS_S = (0.0, 0.2, 0.4, 0.6, 0.8)
MIN_ACCURACY = 0.80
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


def transition_counts(predicted):
    labels = predicted["chord"].to_numpy()
    pairs = list(zip(labels[:-1], labels[1:]))
    chord_to_chord = sum("unknown" not in pair for pair in pairs)
    return chord_to_chord, len(pairs) - chord_to_chord


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    import tensorflow as tf

    output_dir = MODELS_DIR / "gap_filling"
    output_dir.mkdir(parents=True, exist_ok=True)
    models = pd.read_csv(MODELS_DIR / "cnn_gru" / "architecture_results.csv").query(
        "architecture == 'cnn'"
    )
    if sorted(models["seed"]) != [7, 21, 42]:
        raise ValueError("Expected the three CNN seeds from run_cnn_gru.py.")
    *_, validation_sequences = prepare_data()
    decoder = DECODING_MODES[DECODER_MODE]

    per_recording = []
    for candidate in models.to_dict("records"):
        model = tf.keras.models.load_model(candidate["model_path"], compile=False)
        config = json.loads(Path(candidate["config_path"]).read_text())
        digest = hashlib.sha256(Path(candidate["model_path"]).read_bytes()).hexdigest()
        cache_dir = MODELS_DIR / "smoothing" / candidate["name"] / "windows"
        for recording_id, reference in validation_sequences.groupby("recording_id", sort=True):
            reference = reference.sort_values("start_s")
            windows, probabilities, duration, _ = load_or_predict_windows(
                model,
                Path(reference["microphone_path"].iloc[0]),
                config,
                digest,
                cache_dir,
                recording_id,
                DECODER_STEP_S,
            )
            decoded = decode_windows(
                windows, probabilities, duration, config["classes"], **decoder
            )
            for gap in GAPS_S:
                predicted = fill_short_unknown(decoded, gap)
                chord_to_chord, with_unknown = transition_counts(predicted)
                per_recording.append(
                    {
                        "seed": candidate["seed"],
                        "max_gap_s": gap,
                        "recording_id": recording_id,
                        "chord_to_chord_changes": chord_to_chord,
                        "unknown_transitions": with_unknown,
                        **score_timeline(reference, predicted, duration),
                    }
                )

    records = pd.DataFrame(per_recording)
    per_run = []
    for (seed, gap), frame in records.groupby(["seed", "max_gap_s"]):
        aggregate = aggregate_temporal_metrics(frame)
        per_run.append(
            {
                "seed": seed,
                "max_gap_s": gap,
                **{m: aggregate[m] for m in METRICS},
                "chord_to_chord_changes": int(frame["chord_to_chord_changes"].sum()),
                "unknown_transitions": int(frame["unknown_transitions"].sum()),
            }
        )
    per_run = pd.DataFrame(per_run)
    summary = per_run.drop(columns="seed").groupby("max_gap_s").agg(["mean", "std"])
    flat = summary.copy()
    flat.columns = [f"{metric}_{stat}" for metric, stat in flat.columns]
    flat = flat.reset_index()
    flat["meets_accuracy_rule"] = flat["supported_time_accuracy_mean"] >= MIN_ACCURACY
    eligible = flat[flat["meets_accuracy_rule"]]
    selected = (eligible if len(eligible) else flat).sort_values(
        ["boundary_f1_mean", "supported_time_accuracy_mean"], ascending=False
    ).iloc[0]
    selection = {
        "selected_max_gap_s": float(selected["max_gap_s"]),
        "rule": f"max mean boundary_f1 with mean supported_time_accuracy >= {MIN_ACCURACY}",
        "rule_satisfied": bool(len(eligible)),
        "decoder": {"step_s": DECODER_STEP_S, **decoder},
        "split": "validation (guitarist 03)",
        "test_evaluated": False,
    }
    records.to_csv(output_dir / "gap_filling_per_recording.csv", index=False)
    per_run.to_csv(output_dir / "gap_filling_per_run.csv", index=False)
    flat.to_csv(output_dir / "gap_filling_summary.csv", index=False)
    (output_dir / "gap_filling_selection.json").write_text(json.dumps(selection, indent=2))

    pd.set_option("display.width", 240)
    show = ["max_gap_s", "supported_time_accuracy_mean", "accepted_supported_accuracy_mean",
            "unsupported_rejection_rate_mean", "boundary_precision_mean",
            "boundary_recall_mean", "boundary_f1_mean", "boundary_f1_std",
            "predicted_boundaries_mean", "chord_to_chord_changes_mean",
            "unknown_transitions_mean", "meets_accuracy_rule"]
    print("\nMean over seeds 42/7/21 (validation, guitarist 03):")
    print(flat[show].round(3).to_string(index=False))
    print("\nPer seed:")
    print(per_run.round(3).to_string(index=False))
    print("\nSelection:", json.dumps(selection))

    with experiment_run(
        "cnn-gap-filling-validation",
        {
            "split": "validation (guitarist 03)",
            "models": list(models["name"]),
            "decoder": {"step_s": DECODER_STEP_S, **decoder},
            "max_gap_s": list(GAPS_S),
            "rule": "same chord both sides -> fill; different -> split at midpoint; edges and longer gaps stay unknown",
            "selection_rule": selection["rule"],
        },
        enabled=not args.no_wandb,
        job_type="evaluation",
    ) as run:
        if run is not None:
            for record in flat.to_dict("records"):
                run.log({k: v for k, v in record.items() if not isinstance(v, bool)})
            run.summary.update(selection)
        log_experiment_tables(
            run,
            {"validation/gap_filling_summary": flat, "validation/gap_filling_per_run": per_run},
            [
                output_dir / "gap_filling_per_run.csv",
                output_dir / "gap_filling_summary.csv",
                output_dir / "gap_filling_selection.json",
            ],
            artifact_name="cnn-gap-filling-validation",
        )
        if run is not None:
            print("\nW&B:", run.url)


if __name__ == "__main__":
    main()
