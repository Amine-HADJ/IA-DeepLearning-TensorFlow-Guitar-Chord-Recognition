"""Final predictive test evaluation of the already selected, frozen neural system."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, f1_score

from .audio import prepare_audio_sets
from .features import normalized_clip_inputs
from .temporal_evaluation import evaluate_temporal_model


def freeze_system(project_root, output_dir):
    """Record selected weights/configuration before test inference; refuse silent reselection."""
    project_root, output_dir = Path(project_root), Path(output_dir)
    selection_path = project_root / "models/hybrid/selection.json"
    selection = json.loads(selection_path.read_text())
    if selection["alpha"] != 0 or selection["variant"] != "cnn":
        raise ValueError(
            "This final evaluator expects the neural system selected in part 10."
        )
    paths = {
        key: project_root / selection[key]
        for key in ["model_path", "model_config_path", "decoder_config_path"]
    }
    manifest = {
        "selection": selection,
        "files_sha256": {
            str(path.relative_to(project_root)): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in [selection_path, *paths.values()]
        },
        "evaluation_role": "test",
        "policy": "no fitting, tuning, or selection on test results",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    frozen_path = output_dir / "frozen_system.json"
    if frozen_path.exists() and json.loads(frozen_path.read_text()) != manifest:
        raise ValueError(
            "The system changed after final evaluation was frozen. Preserve the original test report."
        )
    frozen_path.write_text(json.dumps(manifest, indent=2))
    return paths, manifest


def evaluate_final_test(segments, sequences, project_root, output_dir):
    """Report the fixed classifier on isolated intervals and the complete test timelines."""
    output_dir = Path(output_dir)
    paths, frozen = freeze_system(project_root, output_dir)
    config = json.loads(paths["model_config_path"].read_text())
    decoder = json.loads(paths["decoder_config_path"].read_text())
    expected = set(config["split"]["guitarists"]["test"])
    for frame in [segments, sequences]:
        if (
            frame.empty
            or set(frame["split"]) != {"test"}
            or set(frame["guitarist_id"]) != expected
        ):
            raise ValueError(
                "Final evaluation requires the fixed test guitarist(s), not train/validation."
            )
    model = tf.keras.models.load_model(paths["model_path"], compile=False)
    audio, _ = prepare_audio_sets(
        {"test": segments}, config["sample_rate"], config["clip_duration_seconds"]
    )
    labels = audio["test"]["labels"]
    probabilities = model.predict(
        normalized_clip_inputs(audio["test"]["waveforms"], config), verbose=0
    )
    predictions = probabilities.argmax(axis=1)
    report = pd.DataFrame(
        classification_report(
            labels,
            predictions,
            labels=range(len(config["classes"])),
            target_names=config["classes"],
            output_dict=True,
            zero_division=0,
        )
    ).T
    clip_metrics = {
        "clips": len(labels),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(
            f1_score(
                labels,
                predictions,
                labels=range(len(config["classes"])),
                average="macro",
                zero_division=0,
            )
        ),
    }
    prediction_table = (
        segments[["segment_id", "target_chord"]].reset_index(drop=True).copy()
    )
    prediction_table["predicted_chord"] = [
        config["classes"][index] for index in predictions
    ]
    prediction_table["softmax_score"] = probabilities.max(axis=1)
    prediction_table["correct"] = predictions == labels
    temporal_records, temporal_summary, timelines, temporal_config = (
        evaluate_temporal_model(
            model,
            sequences,
            config,
            paths["model_path"],
            output_dir / "temporal",
            step_s=decoder["step_s"],
            modes={
                "selected": {
                    key: value for key, value in decoder.items() if key != "step_s"
                }
            },
            evaluation_split="test",
        )
    )
    # Check that no model/selection/configuration file changed during inference.
    freeze_system(project_root, output_dir)
    report.to_csv(output_dir / "class_report.csv")
    prediction_table.to_csv(output_dir / "clip_predictions.csv", index=False)
    np.savez_compressed(
        output_dir / "clip_probabilities.npz",
        labels=labels,
        probabilities=probabilities,
    )
    (output_dir / "clip_metrics.json").write_text(json.dumps(clip_metrics, indent=2))
    return (
        clip_metrics,
        report,
        prediction_table,
        temporal_records,
        temporal_summary,
        timelines,
        frozen,
    )
