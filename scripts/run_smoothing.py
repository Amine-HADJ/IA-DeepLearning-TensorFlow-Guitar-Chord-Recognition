"""Temporal smoothing width study on validation (guitarist 03) only.

Question: does averaging the window probabilities over more neighbours remove
false chord changes without losing real ones?

Fixed: the three 1 s gain/noise CNNs trained by run_cnn_gru.py (seeds 42/7/21),
0.2 s step, score >= 0.6, margin >= 0.1, silence RMS 1e-4.
Varied: smoothing over 3 / 5 / 7 / 9 / 11 windows (0.6 to 2.2 s), centred.
Selection: best mean boundary F1 with mean supported-time accuracy >= 80 %.
The test guitarist (05) is not loaded. Run from the repository root:

    python scripts/run_smoothing.py [--no-wandb]
"""

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402

from src.config import MODELS_DIR  # noqa: E402
from src.temporal_evaluation import evaluate_temporal_model  # noqa: E402
from src.tracking import experiment_run, log_experiment_tables  # noqa: E402
from run_cnn_gru import prepare_data, DECODER_STEP_S  # noqa: E402

SIZES = (3, 5, 7, 9, 11)
MIN_ACCURACY = 0.80
# Part-9 guardrails, reported for transparency (not the agreed selection rule).
MIN_COVERAGE, MIN_REJECTION = 0.85, 0.15
METRICS = [
    "supported_time_accuracy",
    "supported_prediction_coverage",
    "unsupported_rejection_rate",
    "boundary_precision",
    "boundary_recall",
    "boundary_f1",
    "predicted_boundaries",
    "reference_boundaries",
]


def mode(size):
    return dict(min_score=0.6, min_margin=0.1, smoothing_frames=size, silence_rms=1e-4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    import tensorflow as tf

    source_dir = MODELS_DIR / "cnn_gru"
    output_dir = MODELS_DIR / "smoothing"
    models = pd.read_csv(source_dir / "architecture_results.csv").query(
        "architecture == 'cnn'"
    )
    if sorted(models["seed"]) != [7, 21, 42]:
        raise ValueError("Expected the three CNN seeds from run_cnn_gru.py.")
    *_, validation_sequences = prepare_data()

    rows = []
    for candidate in models.to_dict("records"):
        run_dir = output_dir / candidate["name"]
        # Reuse audio-only window predictions; the cache re-checks model/audio hashes.
        cached = source_dir / "temporal" / candidate["name"] / "windows"
        if cached.exists() and not (run_dir / "windows").exists():
            shutil.copytree(cached, run_dir / "windows")
        model = tf.keras.models.load_model(candidate["model_path"], compile=False)
        config = json.loads(Path(candidate["config_path"]).read_text())
        _, summary, _, _ = evaluate_temporal_model(
            model,
            validation_sequences,
            config,
            candidate["model_path"],
            run_dir,
            step_s=DECODER_STEP_S,
            modes={f"smooth-{size}": mode(size) for size in SIZES},
        )
        for name, metrics in summary.iterrows():
            size = int(name.split("-")[1])
            rows.append(
                {
                    "seed": candidate["seed"],
                    "smoothing_windows": size,
                    "smoothing_seconds": round(size * DECODER_STEP_S, 1),
                    **{m: metrics[m] for m in METRICS},
                }
            )

    per_run = pd.DataFrame(rows).sort_values(["smoothing_windows", "seed"])
    summary = (
        per_run.drop(columns="seed")
        .groupby(["smoothing_windows", "smoothing_seconds"])
        .agg(["mean", "std"])
    )
    flat = summary.copy()
    flat.columns = [f"{metric}_{stat}" for metric, stat in flat.columns]
    flat = flat.reset_index()
    flat["meets_accuracy_rule"] = flat["supported_time_accuracy_mean"] >= MIN_ACCURACY
    flat["meets_part9_guardrails"] = (
        flat["meets_accuracy_rule"]
        & (flat["supported_prediction_coverage_mean"] >= MIN_COVERAGE)
        & (flat["unsupported_rejection_rate_mean"] >= MIN_REJECTION)
    )
    eligible = flat[flat["meets_accuracy_rule"]]
    selected = (eligible if len(eligible) else flat).sort_values(
        ["boundary_f1_mean", "supported_time_accuracy_mean"], ascending=False
    ).iloc[0]

    output_dir.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(output_dir / "smoothing_per_run.csv", index=False)
    flat.to_csv(output_dir / "smoothing_summary.csv", index=False)
    selection = {
        "selected_smoothing_windows": int(selected["smoothing_windows"]),
        "selected_smoothing_seconds": float(selected["smoothing_seconds"]),
        "rule": f"max mean boundary_f1 with mean supported_time_accuracy >= {MIN_ACCURACY}",
        "rule_satisfied": bool(len(eligible)),
        "split": "validation (guitarist 03)",
        "test_used": False,
    }
    (output_dir / "smoothing_selection.json").write_text(json.dumps(selection, indent=2))

    pd.set_option("display.width", 220)
    show = ["smoothing_windows", "smoothing_seconds", "supported_time_accuracy_mean",
            "supported_prediction_coverage_mean", "unsupported_rejection_rate_mean",
            "boundary_precision_mean", "boundary_recall_mean", "boundary_f1_mean",
            "boundary_f1_std", "predicted_boundaries_mean", "meets_accuracy_rule",
            "meets_part9_guardrails"]
    print("\nMean over seeds 42/7/21 (validation, guitarist 03):")
    print(flat[show].round(3).to_string(index=False))
    print("\nPer seed:")
    print(per_run.round(3).to_string(index=False))
    print("\nSelection:", json.dumps(selection))

    with experiment_run(
        "cnn-smoothing-width-validation",
        {
            "split": "validation (guitarist 03)",
            "models": list(models["name"]),
            "step_s": DECODER_STEP_S,
            "min_score": 0.6,
            "min_margin": 0.1,
            "smoothing_windows": list(SIZES),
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
            {"validation/smoothing_summary": flat, "validation/smoothing_per_run": per_run},
            [
                output_dir / "smoothing_per_run.csv",
                output_dir / "smoothing_summary.csv",
                output_dir / "smoothing_selection.json",
            ],
            artifact_name="cnn-smoothing-width-validation",
        )
        if run is not None:
            print("\nW&B:", run.url)


if __name__ == "__main__":
    main()
