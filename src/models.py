"""Keras models compared in the project.

All models read the same input: a CQT window of shape (216, 43, 1)
(pitch bins, time frames, 1 channel), produced by src/features.py.

- build_note_model("cnn"): the main model. A CNN that outputs
    "notes": 12 sigmoids, P(note C..B is sounding)   (multi-label)
    "bass" : 12-way softmax, which note is the lowest (single-label)
  Its outputs are named by the Prolog rules (src/symbolic).
- build_note_model("mlp"): same outputs, but a multilayer perceptron on the
  time-averaged spectrum: shows what the convolutions add.
- build_chord_model(): the end-to-end alternative: the same CNN body, but a
  single softmax over chord names, no rules. Comparison target for the report.
"""

from __future__ import annotations

import keras
from keras import layers

from src.config import CQT_N_BINS
from src.features import BINS_PER_SEMITONE, N_FRAMES

INPUT_SHAPE = (CQT_N_BINS, N_FRAMES, 1)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def conv_block(x, filters: int, pool: tuple[int, int], name: str):
    """Conv 3x3 -> batch normalisation -> ReLU -> max-pooling."""
    x = layers.Conv2D(filters, (3, 3), padding="same", use_bias=False, name=f"{name}_conv")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    x = layers.Activation("relu", name=f"{name}_relu")(x)
    return layers.MaxPooling2D(pool, name=f"{name}_pool")(x)


def cnn_body(inputs, filters=(32, 64, 64), dense_units: int = 256, dropout: float = 0.3):
    """Shared convolutional feature extractor.

    Design for pitch: convolutions slide along pitch and time, so a pattern
    learned for one note (fundamental + harmonics) is recognised for every
    note. Pooling is applied mostly along time; along pitch we pool only once,
    by 3 bins = 1 semitone, so the network keeps semitone resolution (which
    note) while tolerating slight detuning. Time is then averaged out: a 1 s
    window is treated as one chord.
    """
    x = conv_block(inputs, filters[0], pool=(BINS_PER_SEMITONE, 2), name="block1")  # 216 -> 72 semitones
    x = conv_block(x, filters[1], pool=(1, 2), name="block2")
    x = conv_block(x, filters[2], pool=(1, 2), name="block3")
    # Average over the remaining time frames -> (72 semitones, channels)
    x = layers.AveragePooling2D(pool_size=(1, x.shape[2]), name="time_average")(x)
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dropout(dropout, name="dropout1")(x)
    x = layers.Dense(dense_units, activation="relu", name="dense")(x)
    return layers.Dropout(dropout, name="dropout2")(x)


def mlp_body(inputs, hidden=(512, 256), dropout: float = 0.3):
    """Multilayer perceptron on the time-averaged spectrum (216 values)."""
    x = layers.AveragePooling2D(pool_size=(1, N_FRAMES), name="time_average")(inputs)
    x = layers.Flatten(name="flatten")(x)
    for i, units in enumerate(hidden, start=1):
        x = layers.Dense(units, activation="relu", name=f"dense{i}")(x)
        x = layers.Dropout(dropout, name=f"dropout{i}")(x)
    return x


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def build_note_model(kind: str = "cnn", learning_rate: float = 1e-3,
                     bass_loss_weight: float = 0.5, **body_kwargs) -> keras.Model:
    """Note detector with two outputs, "notes" (12 sigmoids) and "bass" (softmax).

    Losses: binary cross-entropy for the 12 independent notes, sparse
    categorical cross-entropy for the bass class. The bass loss is weighted
    lower because it is an auxiliary task (and is masked on silent windows).
    """
    inputs = keras.Input(shape=INPUT_SHAPE, name="cqt")
    if kind == "cnn":
        features = cnn_body(inputs, **body_kwargs)
    elif kind == "mlp":
        features = mlp_body(inputs, **body_kwargs)
    else:
        raise ValueError(f"kind must be 'cnn' or 'mlp', got {kind!r}")

    outputs = {
        "notes": layers.Dense(12, activation="sigmoid", name="notes")(features),
        "bass": layers.Dense(12, activation="softmax", name="bass")(features),
    }
    model = keras.Model(inputs, outputs, name=f"{kind}_notes")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss={"notes": keras.losses.BinaryCrossentropy(),
              "bass": keras.losses.SparseCategoricalCrossentropy()},
        loss_weights={"notes": 1.0, "bass": bass_loss_weight},
        metrics={
            "notes": [keras.metrics.BinaryAccuracy(name="acc"),
                      keras.metrics.Precision(name="precision"),
                      keras.metrics.Recall(name="recall"),
                      keras.metrics.AUC(name="auc")],
            "bass": [keras.metrics.SparseCategoricalAccuracy(name="acc")],
        },
    )
    return model


def build_chord_model(n_classes: int, learning_rate: float = 1e-3, **body_kwargs) -> keras.Model:
    """End-to-end chord classifier: same CNN body, one softmax over chord classes."""
    inputs = keras.Input(shape=INPUT_SHAPE, name="cqt")
    features = cnn_body(inputs, **body_kwargs)
    outputs = {"chord": layers.Dense(n_classes, activation="softmax", name="chord")(features)}
    model = keras.Model(inputs, outputs, name="cnn_chord")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss={"chord": keras.losses.SparseCategoricalCrossentropy()},
        metrics={"chord": [keras.metrics.SparseCategoricalAccuracy(name="acc")]},
    )
    return model
