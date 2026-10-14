"""Train one note model and save everything needed for the report.

Each run gets a name and writes:
    models/<name>.keras          trained weights (best epoch on validation)
    runs/<name>/config.json      every setting of the run (for reproducibility)
    runs/<name>/history.csv      loss and metrics per epoch (learning curves)
    runs/<name>/val_metrics.json validation scores: notes, and chords via the rules

Examples (from the repository root):

    python -m src.train --name cnn_base
    python -m src.train --name mlp_base --kind mlp
    python -m src.train --name cnn_no_augment --no-augment
    python -m src.train --name cnn_lr3e-4 --learning-rate 3e-4
"""

from __future__ import annotations

import argparse
import json
import time

import keras

from src.config import BATCH_SIZE, MODELS_DIR, RANDOM_SEED, RUNS_DIR
from src.evaluate import evaluate_note_model
from src.features import load_split, make_dataset
from src.models import build_note_model


def train_note_model(name: str, kind: str = "cnn", epochs: int = 40,
                     batch_size: int = BATCH_SIZE, learning_rate: float = 1e-3,
                     dropout: float = 0.3, augment: bool = True,
                     train_sources=("mix", "mic"), patience: int = 8) -> dict:
    """Train, keep the best epoch (lowest validation loss), evaluate and save."""
    config = dict(name=name, kind=kind, epochs=epochs, batch_size=batch_size,
                  learning_rate=learning_rate, dropout=dropout, augment=augment,
                  train_sources=list(train_sources), val_source="mix",
                  patience=patience, seed=RANDOM_SEED)
    run_dir = RUNS_DIR / name
    run_dir.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    keras.utils.set_random_seed(RANDOM_SEED)  # same initial weights and shuffling every run

    x_train, notes_train, bass_train, _ = load_split("train", sources=train_sources)
    x_val, notes_val, bass_val, _ = load_split("val", sources=("mix",))
    train_data = make_dataset(x_train, notes_train, bass_train, batch_size,
                              training=True, augment=augment)
    val_data = make_dataset(x_val, notes_val, bass_val, batch_size)
    print(f"[{name}] train windows: {len(x_train)}, validation windows: {len(x_val)}")

    model = build_note_model(kind, learning_rate=learning_rate, dropout=dropout)
    callbacks = [
        # Stop when validation loss has not improved for `patience` epochs,
        # and roll back to the best epoch (guards against overfitting).
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                      restore_best_weights=True),
        # Halve the learning rate when validation loss plateaus.
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                          patience=max(2, patience // 2), min_lr=1e-5),
        keras.callbacks.CSVLogger(str(run_dir / "history.csv")),
    ]

    start = time.time()
    model.fit(train_data, validation_data=val_data, epochs=epochs,
              callbacks=callbacks, shuffle=False, verbose=2)
    minutes = (time.time() - start) / 60

    model.save(MODELS_DIR / f"{name}.keras")
    results = evaluate_note_model(model, split="val", source="mix")
    results["training_minutes"] = round(minutes, 2)
    (run_dir / "val_metrics.json").write_text(json.dumps(results, indent=2))

    notes = results["notes"]
    chords = results["chords_network_rules"]
    oracle = results["chords_oracle_rules"]
    print(f"\n[{name}] trained in {minutes:.1f} min")
    print(f"  notes : F1 micro {notes['f1_micro']:.3f} | F1 macro {notes['f1_macro']:.3f} | "
          f"exact {notes['exact_match']:.3f} | bass acc {notes['bass_acc']:.3f}")
    print(f"  chords (network + rules) vs oracle, on {results['n_windows_chords']} windows:")
    for level in chords:
        print(f"    {level:<9} {chords[level]['accuracy']:.3f}   (oracle {oracle[level]['accuracy']:.3f})")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a note model (CNN or MLP).")
    parser.add_argument("--name", required=True, help="run name (folder in runs/, file in models/)")
    parser.add_argument("--kind", choices=("cnn", "mlp"), default="cnn")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--no-augment", action="store_true", help="disable pitch-shift augmentation")
    parser.add_argument("--train-sources", nargs="+", default=["mix", "mic"], choices=("mix", "mic"))
    parser.add_argument("--patience", type=int, default=8)
    args = parser.parse_args()
    train_note_model(args.name, kind=args.kind, epochs=args.epochs, batch_size=args.batch_size,
                     learning_rate=args.learning_rate, dropout=args.dropout,
                     augment=not args.no_augment, train_sources=args.train_sources,
                     patience=args.patience)


if __name__ == "__main__":
    main()
