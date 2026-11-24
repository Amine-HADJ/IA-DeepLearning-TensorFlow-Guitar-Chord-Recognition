"""Controlled CNN vs CNN+GRU comparison on validation (guitarist 03) only.

Run from the repository root:

    python scripts/run_cnn_gru.py            # W&B on for CNN+GRU runs
    python scripts/run_cnn_gru.py --no-wandb # fully local

Both architectures use the part-9 deployment setting: 1 s clips, clean + gain/noise
training data, Adam 0.001, batch 32, early stopping on validation loss, then the
frozen deployment decoder (0.2 s step, "filtered" mode). The CNN is retrained
locally as a same-machine reference and is never uploaded again. The test
guitarist (05) is not loaded.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.config import DATA_DIR, MODELS_DIR  # noqa: E402
from src.downloads import download_and_verify  # noqa: E402
from src.inventory import inspect_recordings  # noqa: E402
from src.annotations import inspect_segments  # noqa: E402
from src.labels import select_classes  # noqa: E402
from src.splits import split_data  # noqa: E402
from src.sequences import build_sequence_inventory  # noqa: E402
from src.cnn_gru import run_architecture_comparison  # noqa: E402
from src.temporal_search import DECODING_MODES  # noqa: E402
from src.temporal_evaluation import evaluate_temporal_model  # noqa: E402
from src.tracking import experiment_run, log_experiment_tables  # noqa: E402

SPLIT_GUITARISTS = {"train": ["00", "01", "02", "04"], "validation": ["03"], "test": ["05"]}
DECODER_STEP_S, DECODER_MODE = 0.2, "filtered"  # frozen part-9 deployment decoder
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


def prepare_data():
    """Same selection and split as notebook parts 2, 3 and 5."""
    _, microphone, pickup, annotations = download_and_verify(DATA_DIR)
    recordings = inspect_recordings(microphone, pickup, annotations)
    _, comp_segments = inspect_segments(recordings)
    *_, selected_classes, selected_segments, class_to_id = select_classes(
        comp_segments, recordings, 20, 6, 4
    )
    _, splits, _, _, guitarist_to_split = split_data(
        selected_segments, selected_classes, SPLIT_GUITARISTS
    )
    split_config = {
        "strategy": "held_out_guitarists",
        "guitarists": SPLIT_GUITARISTS,
        "classes": selected_classes,
        "interval_counts": {name: len(frame) for name, frame in splits.items()},
    }
    sequences = build_sequence_inventory(
        comp_segments, recordings, guitarist_to_split, class_to_id
    )
    validation_sequences = sequences.query("split == 'validation'").copy()
    controlled = {name: splits[name] for name in ["train", "validation"]}
    return controlled, selected_classes, split_config, validation_sequences


def evaluate_temporally(results, validation_sequences, output_dir):
    import tensorflow as tf

    rows = []
    for candidate in results.to_dict("records"):
        model = tf.keras.models.load_model(candidate["model_path"], compile=False)
        config = json.loads(Path(candidate["config_path"]).read_text())
        _, summary, _, _ = evaluate_temporal_model(
            model,
            validation_sequences,
            config,
            candidate["model_path"],
            output_dir / "temporal" / candidate["name"],
            step_s=DECODER_STEP_S,
            modes={DECODER_MODE: DECODING_MODES[DECODER_MODE]},
        )
        rows.append({**candidate, **summary.iloc[0].to_dict()})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 21])
    args = parser.parse_args()
    wandb_on = not args.no_wandb
    output_dir = MODELS_DIR / "cnn_gru"

    controlled, classes, split_config, validation_sequences = prepare_data()
    results, _ = run_architecture_comparison(
        controlled,
        classes,
        split_config,
        output_dir,
        seeds=tuple(args.seeds),
        wandb_architectures=("cnn_gru",) if wandb_on else (),
    )
    temporal = evaluate_temporally(results, validation_sequences, output_dir)
    available = [m for m in METRICS if m in temporal.columns]
    columns = ["name", "architecture", "seed", "parameters", "best_epoch",
               "validation_accuracy", "validation_macro_f1", *available]
    temporal = temporal[columns]
    summary = temporal.groupby("architecture")[
        ["parameters", "validation_accuracy", "validation_macro_f1", *available]
    ].agg(["mean", "std"])
    temporal.to_csv(output_dir / "architecture_temporal_results.csv", index=False)
    summary.to_csv(output_dir / "architecture_temporal_summary.csv")
    pd.set_option("display.width", 200)
    print("\nPer run (validation, guitarist 03):")
    print(temporal.drop(columns=["name"]).round(3).to_string(index=False))
    print("\nMean / sample SD over seeds:")
    print(summary.round(3).to_string())

    flat = summary.copy()
    flat.columns = [f"{metric}_{stat}" for metric, stat in flat.columns]
    flat = flat.reset_index()
    with experiment_run(
        "cnn-gru-vs-cnn-temporal-validation",
        {
            "split": split_config,
            "seeds": args.seeds,
            "clip_seconds": 1.0,
            "augmentation": "gain_noise",
            "decoder": {"step_s": DECODER_STEP_S, **DECODING_MODES[DECODER_MODE]},
            "cnn_reference": "retrained locally, not uploaded again",
        },
        enabled=wandb_on,
        job_type="evaluation",
    ) as run:
        if run is not None:
            for record in flat.to_dict("records"):
                prefix = f"validation/{record['architecture']}"
                run.summary.update(
                    {f"{prefix}/{k}": v for k, v in record.items() if k != "architecture"}
                )
        log_experiment_tables(
            run,
            {"validation/per_run": temporal, "validation/summary": flat},
            [
                output_dir / "architecture_results.csv",
                output_dir / "architecture_temporal_results.csv",
                output_dir / "architecture_temporal_summary.csv",
            ],
            artifact_name="cnn-gru-vs-cnn-validation",
        )
        if run is not None:
            print("\nW&B comparison:", run.url)


if __name__ == "__main__":
    main()
