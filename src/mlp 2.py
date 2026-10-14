"""Small TensorFlow MLP baselines and validation-only model selection."""

import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

from .tracking import experiment_run, log_metrics, training_callbacks, log_model_artifact


def build_mlp(hidden_units, num_classes, learning_rate=.001, dropout=.1):
    """Twelve chroma inputs avoid flattening a large spectrogram."""
    model = tf.keras.Sequential([tf.keras.Input(shape=(12,))])
    for units in hidden_units:
        model.add(tf.keras.layers.Dense(units, activation="relu"))
        if dropout:
            model.add(tf.keras.layers.Dropout(dropout))
    model.add(tf.keras.layers.Dense(num_classes, activation="softmax"))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy", metrics=["accuracy"],
    )
    return model


def train_mlp_experiments(train_x, train_y, val_x, val_y, class_names,
                          configurations, output_dir, context, normalization,
                          epochs=120, batch_size=32, seed=42, wandb_enabled=False):
    """Train independent runs; this function never accepts the test set."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for features, labels in [(train_x, train_y), (val_x, val_y)]:
        if features.shape != (len(labels), 12) or not np.isfinite(features).all():
            raise ValueError("Expected finite 12-dimensional features aligned with labels.")
        if np.any(labels < 0) or np.any(labels >= len(class_names)):
            raise ValueError("Class identifiers are outside the configured vocabulary.")

    normalization_path = output_dir / "chroma_normalization.json"
    normalization_path.write_text(json.dumps(normalization, indent=2))
    results, histories = [], {}
    for configuration in configurations:
        hidden = configuration["hidden_units"]
        lr = configuration["learning_rate"]
        name = f"mlp-{'x'.join(map(str, hidden))}-lr{lr:g}"
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        model = build_mlp(hidden, len(class_names), lr)
        config = {
            **context, "model_type": "MLP", "feature": "mean_chroma_stft",
            "hidden_units": list(hidden), "learning_rate": lr, "dropout": .1,
            "max_epochs": epochs, "batch_size": batch_size, "seed": seed,
            "parameter_count": model.count_params(), "classes": list(class_names),
            "normalization": normalization, "early_stopping_monitor": "val_loss",
            "early_stopping_patience": 12,
            "tensorflow_version": tf.__version__,
        }
        print(f"\n{name}: {model.count_params():,} parameters", flush=True)
        with experiment_run(name, config, enabled=wandb_enabled, job_type="training") as run:
            started = perf_counter()
            history = model.fit(
                train_x, train_y, validation_data=(val_x, val_y),
                epochs=epochs, batch_size=batch_size, shuffle=True, verbose=0,
                callbacks=training_callbacks(run) + [
                    tf.keras.callbacks.EarlyStopping(
                        monitor="val_loss", patience=12, restore_best_weights=True,
                    ),
                ],
            )
            predictions = model.predict(val_x, verbose=0).argmax(axis=1)
            metrics = {
                "validation/accuracy": float(accuracy_score(val_y, predictions)),
                "validation/macro_f1": float(f1_score(
                    val_y, predictions, labels=range(len(class_names)),
                    average="macro", zero_division=0,
                )),
            }
            model_path = output_dir / f"{name}.keras"
            model.save(model_path)
            best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
            log_metrics(run, {
                **metrics, "training/epochs_run": len(history.epoch),
                "training/best_epoch": best_epoch,
                "training/duration_s": perf_counter() - started,
            })
            log_model_artifact(run, model_path, normalization_path)
            histories[name] = history.history
            (output_dir / f"{name}-history.json").write_text(json.dumps(history.history))
            (output_dir / f"{name}-config.json").write_text(json.dumps(config, indent=2))
            results.append({
                "name": name, "hidden_units": str(list(hidden)), "learning_rate": lr,
                "parameters": model.count_params(), "epochs_run": len(history.epoch),
                "best_epoch": best_epoch,
                "validation_accuracy": metrics["validation/accuracy"],
                "validation_macro_f1": metrics["validation/macro_f1"],
                "model_path": str(model_path), "wandb_url": run.url if run else None,
            })
            print(f"Validation accuracy: {metrics['validation/accuracy']:.1%}; "
                  f"macro-F1: {metrics['validation/macro_f1']:.3f}", flush=True)

    table = pd.DataFrame(results).sort_values(
        ["validation_macro_f1", "validation_accuracy", "parameters"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    table.to_csv(output_dir / "validation_results.csv", index=False)
    best = table.iloc[0]
    shutil.copyfile(best["model_path"], output_dir / "best.keras")
    best_config_path = output_dir / f"{best['name']}-config.json"
    shutil.copyfile(best_config_path, output_dir / "best-config.json")
    selected_model = tf.keras.models.load_model(output_dir / "best.keras", compile=False)
    return table, histories, selected_model
