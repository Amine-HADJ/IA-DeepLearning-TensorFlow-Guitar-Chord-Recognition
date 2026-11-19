"""Shared experiment lifecycle: fit, validation, persistence, and selection."""

import hashlib
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

from .tracking import (
    experiment_run,
    log_metrics,
    training_callbacks,
    log_model_artifact,
)


def make_dataset(features, labels, batch_size=32, training=False, seed=42):
    """Only training examples are shuffled; validation order remains unchanged."""
    dataset = tf.data.Dataset.from_tensor_slices((features, labels))
    if training:
        dataset = dataset.shuffle(len(labels), seed=seed, reshuffle_each_iteration=True)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def validation_metrics(labels, probabilities, num_classes):
    """Macro-F1 gives every supported chord equal weight, including rare chords."""
    if (
        probabilities.shape != (len(labels), num_classes)
        or not np.isfinite(probabilities).all()
    ):
        raise ValueError("Invalid validation probabilities.")
    predictions = probabilities.argmax(axis=1)
    return {
        "validation/accuracy": float(accuracy_score(labels, predictions)),
        "validation/macro_f1": float(
            f1_score(
                labels,
                predictions,
                labels=range(num_classes),
                average="macro",
                zero_division=0,
            )
        ),
    }


def load_experiments(output_dir):
    """Explicitly load completed local experiments without creating W&B runs."""
    output_dir = Path(output_dir)
    table = pd.read_csv(output_dir / "validation_results.csv")
    histories = {
        name: json.loads((output_dir / f"{name}-history.json").read_text())
        for name in table["name"]
    }
    model = tf.keras.models.load_model(output_dir / "best.keras", compile=False)
    return table, histories, model


def input_fingerprint(*arrays):
    """Identify the exact geometry, dtype, and contents used for an experiment."""
    digest = hashlib.sha256()
    for values in arrays:
        digest.update(str((values.shape, str(values.dtype))).encode())
        digest.update(np.ascontiguousarray(values).tobytes())
    return digest.hexdigest()


def train_experiments(
    train_x,
    train_y,
    val_x,
    val_y,
    class_names,
    configurations,
    model_factory,
    run_name,
    output_dir,
    context,
    normalization,
    feature_shape,
    epochs=120,
    batch_size=32,
    seed=42,
    wandb_enabled=False,
    use_tf_data=False,
    reuse_completed=False,
    verbose=2,
):
    """Select on validation only; no test input is accepted by this interface."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for features, labels in [(train_x, train_y), (val_x, val_y)]:
        if features.shape != (len(labels), *feature_shape) or not len(labels):
            raise ValueError("Input geometry or label alignment is invalid.")
        if not np.isfinite(features).all() or not np.isfinite(labels).all():
            raise ValueError("Inputs and labels must be finite.")
        if not np.issubdtype(labels.dtype, np.integer):
            raise ValueError("Sparse class identifiers must be integers.")
        if np.any(labels < 0) or np.any(labels >= len(class_names)):
            raise ValueError("Class identifier outside vocabulary.")
    # Hash the actual tensors so a completed run cannot be reused with different data.
    fingerprint = input_fingerprint(train_x, train_y, val_x, val_y)
    normalization_path = output_dir / "normalization.json"
    normalization_path.write_text(json.dumps(normalization, indent=2))
    results, histories = [], {}
    for configuration in configurations:
        name = run_name(configuration)
        model_path = output_dir / f"{name}.keras"
        config_path = output_dir / f"{name}-config.json"
        result_path = output_dir / f"{name}-result.json"
        history_path = output_dir / f"{name}-history.json"
        tf.keras.backend.clear_session()
        run_seed = int(configuration.get("seed", seed))
        tf.keras.utils.set_random_seed(run_seed)
        model = model_factory(configuration)
        config = {
            **context,
            **configuration,
            "max_epochs": epochs,
            "batch_size": batch_size,
            "seed": run_seed,
            "parameter_count": model.count_params(),
            "classes": list(class_names),
            "normalization": normalization,
            "early_stopping_monitor": "val_loss",
            "early_stopping_patience": 12,
            "tensorflow_version": tf.__version__,
            "input_fingerprint": fingerprint,
            "input_pipeline": (
                "tf.data_shuffle_batch_prefetch" if use_tf_data else "keras_arrays"
            ),
        }
        config = json.loads(
            json.dumps(config)
        )  # Canonicalize tuples before cache comparison.
        if reuse_completed and all(
            p.exists() for p in [config_path, result_path, history_path, model_path]
        ):
            if json.loads(config_path.read_text()) != config:
                raise ValueError(
                    f"Saved experiment {name} has a different configuration."
                )
            result = json.loads(result_path.read_text())
            if not wandb_enabled or result["wandb_url"]:
                histories[name] = json.loads(history_path.read_text())
                results.append(result)
                print(f"Reusing verified completed experiment: {name}", flush=True)
                continue
        print(f"\n{name}: {model.count_params():,} parameters", flush=True)
        with experiment_run(
            name, config, enabled=wandb_enabled, job_type="training"
        ) as run:
            started = perf_counter()
            callbacks = training_callbacks(run) + [
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=12, restore_best_weights=True
                ),
                tf.keras.callbacks.TerminateOnNaN(),
            ]
            if use_tf_data:
                history = model.fit(
                    make_dataset(train_x, train_y, batch_size, True, run_seed),
                    validation_data=make_dataset(val_x, val_y, batch_size),
                    epochs=epochs,
                    callbacks=callbacks,
                    verbose=verbose,
                )
            else:
                history = model.fit(
                    train_x,
                    train_y,
                    validation_data=(val_x, val_y),
                    epochs=epochs,
                    batch_size=batch_size,
                    shuffle=True,
                    callbacks=callbacks,
                    verbose=0,
                )
            if not all(
                np.isfinite(values).all() for values in history.history.values()
            ):
                raise ValueError(f"Non-finite learning curve in {name}.")
            metrics = validation_metrics(
                val_y,
                model.predict(val_x, batch_size=batch_size, verbose=0),
                len(class_names),
            )
            model.save(model_path)
            best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
            duration = perf_counter() - started
            log_metrics(
                run,
                {
                    **metrics,
                    "training/epochs_run": len(history.epoch),
                    "training/best_epoch": best_epoch,
                    "training/duration_s": duration,
                },
            )
            config_path.write_text(json.dumps(config, indent=2))
            log_model_artifact(run, model_path, normalization_path, config_path)
            result = {
                "name": name,
                **configuration,
                "parameters": model.count_params(),
                "epochs_run": len(history.epoch),
                "best_epoch": best_epoch,
                "validation_accuracy": metrics["validation/accuracy"],
                "validation_macro_f1": metrics["validation/macro_f1"],
                "training_seconds": duration,
                "model_path": str(model_path),
                "wandb_url": run.url if run else None,
            }
            histories[name] = history.history
            history_path.write_text(json.dumps(history.history))
            result_path.write_text(json.dumps(result, indent=2))
            results.append(result)
            print(
                f"Validation accuracy: {metrics['validation/accuracy']:.1%}; "
                f"macro-F1: {metrics['validation/macro_f1']:.3f}",
                flush=True,
            )
    table = (
        pd.DataFrame(results)
        .sort_values(
            ["validation_macro_f1", "validation_accuracy", "parameters"],
            ascending=[False, False, True],
        )
        .reset_index(drop=True)
    )
    table.to_csv(output_dir / "validation_results.csv", index=False)
    best = table.iloc[0]
    shutil.copyfile(best["model_path"], output_dir / "best.keras")
    shutil.copyfile(
        output_dir / f"{best['name']}-config.json", output_dir / "best-config.json"
    )
    return (
        table,
        histories,
        tf.keras.models.load_model(output_dir / "best.keras", compile=False),
    )
