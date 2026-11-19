"""Predeclared temporal decoding comparisons and guarded validation selection."""

import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import tensorflow as tf

from .temporal_evaluation import evaluate_temporal_model

DECODING_MODES = {
    "raw": dict(min_score=0.0, min_margin=0.0, smoothing_frames=1, silence_rms=1e-4),
    "smooth": dict(min_score=0.0, min_margin=0.0, smoothing_frames=3, silence_rms=1e-4),
    "filtered": dict(
        min_score=0.6, min_margin=0.1, smoothing_frames=3, silence_rms=1e-4
    ),
    "strict": dict(
        min_score=0.8, min_margin=0.15, smoothing_frames=3, silence_rms=1e-4
    ),
}


def select_temporal_configuration(
    results, min_accuracy=0.8, min_coverage=0.85, min_rejection=0.15
):
    """Prioritize boundaries while guarding supported recognition and OOV abstention."""
    if results.empty:
        raise ValueError("No temporal configurations to compare.")
    eligible = (
        (results["supported_time_accuracy"] >= min_accuracy)
        & (results["supported_prediction_coverage"] >= min_coverage)
        & (results["unsupported_rejection_rate"] >= min_rejection)
    )
    candidates = results.loc[eligible] if eligible.any() else results
    # Favor fewer predictions / shorter future context only when recognition scores tie.
    selected = (
        candidates.sort_values(
            ["boundary_f1", "supported_time_accuracy", "step_s", "context_seconds"],
            ascending=[False, False, False, True],
        )
        .iloc[0]
        .to_dict()
    )
    selected["selection_constraints_met"] = bool(eligible.any())
    selected["selection_policy"] = {
        "primary": "boundary_f1",
        "min_supported_time_accuracy": min_accuracy,
        "min_supported_prediction_coverage": min_coverage,
        "min_unsupported_rejection_rate": min_rejection,
    }
    return selected


def compare_temporal_contexts(
    context_results,
    sequence,
    output_dir,
    steps=(0.1, 0.2),
    min_accuracy=0.8,
    min_coverage=0.85,
    min_rejection=0.15,
):
    """Evaluate seed 42 for every duration, never select the luckiest seed per context."""
    output_dir = Path(output_dir)
    rows = []
    for candidate in context_results.query("seed == 42").to_dict("records"):
        config = json.loads(Path(candidate["config_path"]).read_text())
        model = tf.keras.models.load_model(candidate["model_path"], compile=False)
        for step in steps:
            seconds = candidate["context_seconds"]
            directory = output_dir / f"context-{seconds:g}s-step-{step:g}s"
            _, summary, _, _ = evaluate_temporal_model(
                model,
                sequence,
                config,
                candidate["model_path"],
                directory,
                step_s=step,
                modes=DECODING_MODES,
            )
            for mode, metrics in summary.iterrows():
                rows.append(
                    {
                        "context_seconds": seconds,
                        "seed": 42,
                        "step_s": step,
                        "mode": mode,
                        "smoothing_seconds": DECODING_MODES[mode]["smoothing_frames"]
                        * step,
                        "model_path": candidate["model_path"],
                        "config_path": candidate["config_path"],
                        "evaluation_dir": str(directory),
                        **metrics.to_dict(),
                    }
                )
    results = pd.DataFrame(rows)
    results["eligible"] = (
        (results.supported_time_accuracy >= min_accuracy)
        & (results.supported_prediction_coverage >= min_coverage)
        & (results.unsupported_rejection_rate >= min_rejection)
    )
    selected = select_temporal_configuration(
        results, min_accuracy, min_coverage, min_rejection
    )
    results.to_csv(output_dir / "temporal_grid.csv", index=False)
    # Save explicit classifier and decoder configurations as one reviewable candidate.
    shutil.copyfile(selected["model_path"], output_dir / "selected.keras")
    model_config = json.loads(Path(selected["config_path"]).read_text())
    (output_dir / "selected-model-config.json").write_text(
        json.dumps(model_config, indent=2)
    )
    decoder = {"step_s": selected["step_s"], **DECODING_MODES[selected["mode"]]}
    (output_dir / "selected-decoder-config.json").write_text(
        json.dumps(decoder, indent=2)
    )
    (output_dir / "selection.json").write_text(json.dumps(selected, indent=2))
    return results, selected


def evaluate_augmentation_models(ablation_results, selected, sequence, output_dir):
    """Freeze the chosen step/thresholds to compare models, not retune each decoder."""
    rows = []
    for candidate in ablation_results.to_dict("records"):
        model = tf.keras.models.load_model(candidate["model_path"], compile=False)
        config = json.loads(Path(candidate["config_path"]).read_text())
        _, summary, _, _ = evaluate_temporal_model(
            model,
            sequence,
            config,
            candidate["model_path"],
            Path(output_dir) / candidate["augmentation"],
            step_s=selected["step_s"],
            modes={selected["mode"]: DECODING_MODES[selected["mode"]]},
        )
        rows.append(
            {"augmentation": candidate["augmentation"], **summary.iloc[0].to_dict()}
        )
    results = pd.DataFrame(rows)
    results.to_csv(Path(output_dir) / "augmentation_temporal_results.csv", index=False)
    return results


def select_deployment_candidate(
    context_selected, ablation_models, ablation_metrics, output_dir
):
    """Apply the same predeclared policy to the context reference and both ablation models."""
    augmented_candidates = ablation_models[
        [
            "augmentation",
            "model_path",
            "config_path",
            "context_seconds",
        ]
    ].merge(ablation_metrics, on="augmentation", validate="one_to_one")
    augmented_candidates["seed"] = 42
    augmented_candidates["mode"] = context_selected["mode"]
    augmented_candidates["step_s"] = context_selected["step_s"]
    candidates = pd.concat(
        [
            pd.DataFrame([{**context_selected, "augmentation": "none"}]),
            augmented_candidates,
        ],
        ignore_index=True,
    )
    policy = context_selected["selection_policy"]
    selected = select_temporal_configuration(
        candidates,
        policy["min_supported_time_accuracy"],
        policy["min_supported_prediction_coverage"],
        policy["min_unsupported_rejection_rate"],
    )
    output_dir = Path(output_dir)
    candidates.to_csv(output_dir / "deployment_candidates.csv", index=False)
    shutil.copyfile(selected["model_path"], output_dir / "deployment-model.keras")
    model_config = json.loads(Path(selected["config_path"]).read_text())
    (output_dir / "deployment-model-config.json").write_text(
        json.dumps(model_config, indent=2)
    )
    decoder = {"step_s": selected["step_s"], **DECODING_MODES[selected["mode"]]}
    (output_dir / "deployment-decoder-config.json").write_text(
        json.dumps(decoder, indent=2)
    )
    # Optional stage-specific fields are not available for every candidate.
    selected = {
        key: value
        for key, value in selected.items()
        if not isinstance(value, float) or np.isfinite(value)
    }
    (output_dir / "deployment-selection.json").write_text(
        json.dumps(selected, indent=2)
    )
    return candidates, selected
