"""Compact chroma MLP architecture and validation-only experiments."""

import tensorflow as tf
from .training import train_experiments


def build_mlp(hidden_units, num_classes, learning_rate=0.001, dropout=0.1):
    """Twelve chroma inputs avoid flattening a large spectrogram."""
    model = tf.keras.Sequential([tf.keras.Input(shape=(12,))])
    for units in hidden_units:
        model.add(tf.keras.layers.Dense(units, activation="relu"))
        if dropout:
            model.add(tf.keras.layers.Dropout(dropout))
    model.add(tf.keras.layers.Dense(num_classes, activation="softmax"))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_mlp_experiments(
    train_x,
    train_y,
    val_x,
    val_y,
    class_names,
    configurations,
    output_dir,
    context,
    normalization,
    epochs=120,
    batch_size=32,
    seed=42,
    wandb_enabled=False,
):
    """Reuse the common experiment runner without changing the MLP architecture."""
    context = {
        **context,
        "model_type": "MLP",
        "feature": "mean_chroma_stft",
        "dropout": 0.1,
    }
    return train_experiments(
        train_x,
        train_y,
        val_x,
        val_y,
        class_names,
        configurations,
        model_factory=lambda config: build_mlp(
            config["hidden_units"], len(class_names), config["learning_rate"]
        ),
        run_name=lambda config: f"mlp-{'x'.join(map(str, config['hidden_units']))}-lr{config['learning_rate']:g}",
        output_dir=output_dir,
        context=context,
        normalization=normalization,
        feature_shape=(12,),
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        wandb_enabled=wandb_enabled,
    )
