"""Controlled context/seed experiments and an equal-size augmentation ablation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .audio import prepare_audio_sets
from .augmentation import augment_waveforms
from .cnn import build_cnn
from .features import prepare_spectrograms, log_spectrogram
from .training import train_experiments, input_fingerprint


def prepare_context(splits, class_names, split_config, seconds, output_dir):
    """Each context fits its own statistics on clean training clips only."""
    if set(splits) != {"train", "validation"}:
        raise ValueError("Controlled experiments accept training and validation only.")
    audio, padding = prepare_audio_sets(splits, duration_s=seconds)
    _, inputs, statistics, _ = prepare_spectrograms(audio)
    context = {
        "dataset": "GuitarSet",
        "dataset_version": "1.1.0",
        "split": split_config,
        "capture": "microphone",
        "sample_rate": 22050,
        "clip_duration_seconds": seconds,
        "crop_strategy": "center",
        "padding": "zeros_at_end",
        "n_fft": 2048,
        "hop_length": 512,
        "window": "hann",
        "stft_center": False,
        "representation": "log1p_stft_magnitude",
        **statistics,
        "class_to_id": {name: index for index, name in enumerate(class_names)},
        "model_type": "CNN",
        "filters": [8, 16],
        "learning_rate": 0.001,
        "feature": "log1p_stft_magnitude",
        "max_frequency_hz": 4000.0,
        "dropout": 0.25,
        "dense_units": 32,
        "batch_normalization": True,
        "time_reduction": "mean_keep_frequency",
        "optimizer": "Adam",
        "input_shape": list(inputs["train"].shape[1:]),
        "source_training_intervals": len(audio["train"]["labels"]),
        "validation_intervals": len(audio["validation"]["labels"]),
    }
    normalization = {
        **statistics,
        "fit_split": "train",
        "method": "global_training_mean_and_std",
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    padding.to_csv(output_dir / "audio_preparation.csv", index=False)
    return audio, inputs, context, normalization


def run_context_experiments(
    splits,
    class_names,
    split_config,
    output_dir,
    baseline_dir,
    durations=(0.5, 1.0, 2.0),
    seeds=(42, 7, 21),
    wandb_enabled=False,
):
    """Same architecture and examples; vary only audio duration and initialization seed."""
    output_dir, baseline_dir = Path(output_dir), Path(baseline_dir)
    rows, histories = [], {}
    for seconds in durations:
        context_dir = output_dir / f"context-{seconds:g}s"
        audio, inputs, context, normalization = prepare_context(
            splits, class_names, split_config, seconds, context_dir
        )
        configurations = [{"seed": seed, "augmentation": "none"} for seed in seeds]
        # The existing 2-second/seed-42 run is exactly this reference; do not train/upload twice.
        baseline_config_path = baseline_dir / "cnn-8x16-lr0.001-config.json"
        if seconds == 2.0 and 42 in seeds and baseline_config_path.exists():
            baseline = json.loads(baseline_config_path.read_text())
            fingerprint = input_fingerprint(
                inputs["train"],
                audio["train"]["labels"],
                inputs["validation"],
                audio["validation"]["labels"],
            )
            if (
                baseline["input_fingerprint"] != fingerprint
                or baseline["seed"] != 42
                or baseline["classes"] != list(class_names)
                or baseline["split"] != split_config
            ):
                raise ValueError(
                    "The saved baseline does not match the controlled experiment."
                )
            result = json.loads(
                (baseline_dir / "cnn-8x16-lr0.001-result.json").read_text()
            )
            result.update(
                seed=42,
                augmentation="none",
                context_seconds=seconds,
                config_path=str(baseline_config_path),
                source="existing_verified_reference",
            )
            rows.append(result)
            histories[result["name"]] = json.loads(
                (baseline_dir / f"{result['name']}-history.json").read_text()
            )
            configurations = [
                config for config in configurations if config["seed"] != 42
            ]
        if configurations:
            table, run_histories, _ = train_experiments(
                inputs["train"],
                audio["train"]["labels"],
                inputs["validation"],
                audio["validation"]["labels"],
                class_names,
                configurations,
                model_factory=lambda config: build_cnn(
                    inputs["train"].shape[1:], len(class_names)
                ),
                run_name=lambda config: f"cnn-{seconds:g}s-seed{config['seed']}",
                output_dir=context_dir,
                context=context,
                normalization=normalization,
                feature_shape=inputs["train"].shape[1:],
                epochs=80,
                batch_size=32,
                wandb_enabled=wandb_enabled,
                use_tf_data=True,
                reuse_completed=True,
                verbose=0,
            )
            for result in table.to_dict("records"):
                result.update(
                    context_seconds=seconds,
                    config_path=str(context_dir / f"{result['name']}-config.json"),
                    source="controlled_training",
                )
                rows.append(result)
            histories.update(run_histories)
    results = (
        pd.DataFrame(rows)
        .sort_values(["context_seconds", "seed"])
        .reset_index(drop=True)
    )
    summary = results.groupby("context_seconds").agg(
        seeds=("seed", "nunique"),
        accuracy_mean=("validation_accuracy", "mean"),
        accuracy_std=("validation_accuracy", "std"),
        macro_f1_mean=("validation_macro_f1", "mean"),
        macro_f1_std=("validation_macro_f1", "std"),
        macro_f1_min=("validation_macro_f1", "min"),
        macro_f1_max=("validation_macro_f1", "max"),
        parameters=("parameters", "first"),
    )
    results.to_csv(output_dir / "context_seed_results.csv", index=False)
    summary.to_csv(output_dir / "context_seed_summary.csv")
    return results, summary, histories


def run_augmentation_ablation(
    splits, class_names, split_config, seconds, output_dir, wandb_enabled=False
):
    """Compare clean+clean with clean+augmented: same source intervals and batch counts."""
    output_dir = Path(output_dir)
    audio, inputs, context, normalization = prepare_context(
        splits, class_names, split_config, seconds, output_dir
    )
    augmented = augment_waveforms(audio["train"]["waveforms"], seed=42)
    raw_augmented = np.stack([log_spectrogram(waveform) for waveform in augmented])
    augmented_inputs = ((raw_augmented - context["train_mean"]) / context["train_std"])[
        ..., None
    ].astype("float32")
    rows, histories = [], {}
    for variant, second_half in [
        ("repeat_clean", inputs["train"]),
        ("gain_noise", augmented_inputs),
    ]:
        training_inputs = np.concatenate([inputs["train"], second_half])
        training_labels = np.tile(audio["train"]["labels"], 2)
        augmentation_context = {
            **context,
            "training_examples": len(training_labels),
            "augmentation_gain_db": (
                [-3.0, 3.0] if variant == "gain_noise" else [0.0, 0.0]
            ),
            "augmentation_snr_db": [25.0, 35.0] if variant == "gain_noise" else None,
            "normalization_fit": "clean_training_only",
            "augmentation_seed": 42,
            "augmentation_copies_per_source": 1,
        }
        table, run_histories, _ = train_experiments(
            training_inputs,
            training_labels,
            inputs["validation"],
            audio["validation"]["labels"],
            class_names,
            [{"seed": 42, "augmentation": variant}],
            model_factory=lambda config: build_cnn(
                training_inputs.shape[1:], len(class_names)
            ),
            run_name=lambda config: f"cnn-{seconds:g}s-{variant}-seed42",
            output_dir=output_dir / variant,
            context=augmentation_context,
            normalization=normalization,
            feature_shape=training_inputs.shape[1:],
            epochs=80,
            batch_size=32,
            wandb_enabled=wandb_enabled,
            use_tf_data=True,
            reuse_completed=True,
            verbose=0,
        )
        result = table.iloc[0].to_dict()
        result.update(
            context_seconds=seconds,
            config_path=str(output_dir / variant / f"{result['name']}-config.json"),
        )
        rows.append(result)
        histories.update(run_histories)
    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "augmentation_results.csv", index=False)
    return results, histories
