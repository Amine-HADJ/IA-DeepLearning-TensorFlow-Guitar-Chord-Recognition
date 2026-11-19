"""Frequency-aware CNN architecture and its controlled experiment grid."""

import tensorflow as tf

from .training import train_experiments


def build_cnn(
    input_shape,
    num_classes,
    filters=(8, 16),
    learning_rate=0.001,
    sample_rate=22050,
    n_fft=2048,
    max_frequency_hz=4000.0,
    dropout=0.25,
):
    """Keep absolute frequency position; average only the final time dimension."""
    if (
        len(input_shape) != 3
        or input_shape[0] != n_fft // 2 + 1
        or input_shape[-1] != 1
    ):
        raise ValueError("Expected a mono one-sided STFT spectrogram.")
    if not 0 < max_frequency_hz <= sample_rate / 2 or len(filters) != 2:
        raise ValueError("Invalid frequency range or convolution configuration.")
    # This fixed frequency cutoff is inside the saved model, including at inference.
    retained_bins = int(max_frequency_hz * n_fft / sample_rate) + 1
    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.Cropping2D(
        ((0, input_shape[0] - retained_bins), (0, 0)), name="keep_0_to_4khz"
    )(inputs)
    for index, channels in enumerate(filters):
        x = tf.keras.layers.Conv2D(
            channels,
            (5, 3) if index == 0 else (3, 3),
            padding="same",
            use_bias=False,
            kernel_initializer="he_normal",
            name=f"convolution_{index + 1}",
        )(x)
        x = tf.keras.layers.BatchNormalization(name=f"batch_norm_{index + 1}")(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.MaxPooling2D((2, 2), name=f"pool_{index + 1}")(x)
    # Temporal averaging retains frequency bins, unlike global 2D averaging.
    x = tf.keras.layers.AveragePooling2D((1, int(x.shape[2])), name="time_average")(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(32, activation="relu", kernel_initializer="he_normal")(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="guitar_chord_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_cnn_experiments(
    train_x,
    train_y,
    val_x,
    val_y,
    class_names,
    configurations,
    output_dir,
    context,
    epochs=80,
    batch_size=32,
    seed=42,
    wandb_enabled=False,
    reuse_completed=True,
):
    """CNN-specific setup; shared training handles tracking and validation selection."""
    shape = train_x.shape[1:]
    context = {
        **context,
        "model_type": "CNN",
        "feature": "log1p_stft_magnitude",
        "input_shape": list(shape),
        "max_frequency_hz": 4000.0,
        "dropout": 0.25,
        "dense_units": 32,
        "time_reduction": "mean_keep_frequency",
        "batch_normalization": True,
        "optimizer": "Adam",
    }
    normalization = {
        "train_mean": context["train_mean"],
        "train_std": context["train_std"],
        "fit_split": "train",
        "method": "global_training_mean_and_std",
    }
    return train_experiments(
        train_x,
        train_y,
        val_x,
        val_y,
        class_names,
        configurations,
        model_factory=lambda config: build_cnn(
            shape,
            len(class_names),
            config["filters"],
            config["learning_rate"],
            context["sample_rate"],
            context["n_fft"],
        ),
        run_name=lambda config: f"cnn-{'x'.join(map(str, config['filters']))}-lr{config['learning_rate']:g}",
        output_dir=output_dir,
        context=context,
        normalization=normalization,
        feature_shape=shape,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        wandb_enabled=wandb_enabled,
        use_tf_data=True,
        reuse_completed=reuse_completed,
    )
