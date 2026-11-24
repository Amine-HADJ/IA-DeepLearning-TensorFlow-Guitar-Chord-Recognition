"""CNN+GRU variant: same convolutional front-end, recurrent temporal summary.

The selected CNN averages the final time axis after two convolution blocks. This
variant keeps the same crop, convolutions, normalization, augmentation and data,
and replaces only that average by a per-step projection followed by a GRU. The
comparison therefore isolates the effect of modelling temporal order inside a
window. Selection and comparison use validation data only.
"""

import numpy as np
import tensorflow as tf

from .augmentation import augment_waveforms
from .cnn import build_cnn
from .context_experiments import prepare_context
from .features import log_spectrogram
from .training import train_experiments


def build_cnn_gru(
    input_shape,
    num_classes,
    filters=(8, 16),
    gru_units=32,
    projection_units=32,
    learning_rate=0.001,
    sample_rate=22050,
    n_fft=2048,
    max_frequency_hz=4000.0,
    dropout=0.25,
):
    """Convolutions keep frequency position; the GRU reads the pooled frames in order."""
    if (
        len(input_shape) != 3
        or input_shape[0] != n_fft // 2 + 1
        or input_shape[-1] != 1
    ):
        raise ValueError("Expected a mono one-sided STFT spectrogram.")
    if not 0 < max_frequency_hz <= sample_rate / 2 or len(filters) != 2:
        raise ValueError("Invalid frequency range or convolution configuration.")
    if gru_units < 1 or projection_units < 1:
        raise ValueError("Recurrent and projection sizes must be positive.")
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
    frequencies, frames, channels = (int(size) for size in x.shape[1:])
    if frames < 2:
        raise ValueError("The window is too short for a recurrent temporal summary.")
    # (frequency, time, channel) -> (time, frequency x channel): one vector per frame.
    x = tf.keras.layers.Permute((2, 1, 3), name="time_first")(x)
    x = tf.keras.layers.Reshape((frames, frequencies * channels), name="frames")(x)
    # Same projection size as the CNN's Dense(32), applied to every frame.
    x = tf.keras.layers.Dense(
        projection_units,
        activation="relu",
        kernel_initializer="he_normal",
        name="frame_projection",
    )(x)
    x = tf.keras.layers.GRU(gru_units, name="temporal_gru")(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="guitar_chord_cnn_gru")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def augmented_training_set(audio, inputs, context, seed=42):
    """Reproduce the selected clean + gain/noise training set of part 9."""
    augmented = augment_waveforms(audio["train"]["waveforms"], seed=seed)
    raw = np.stack([log_spectrogram(waveform) for waveform in augmented])
    augmented_inputs = ((raw - context["train_mean"]) / context["train_std"])[
        ..., None
    ].astype("float32")
    features = np.concatenate([inputs["train"], augmented_inputs])
    labels = np.tile(audio["train"]["labels"], 2)
    return features, labels


def run_architecture_comparison(
    splits,
    class_names,
    split_config,
    output_dir,
    seconds=1.0,
    seeds=(42, 7, 21),
    architectures=("cnn", "cnn_gru"),
    wandb_architectures=("cnn_gru",),
    epochs=80,
):
    """Train CNN and CNN+GRU on identical augmented 1 s clips, for several seeds.

    Only architectures listed in ``wandb_architectures`` are uploaded, so the
    already-tracked CNN reference is reproduced locally without duplicate runs.
    """
    from pathlib import Path

    import pandas as pd

    output_dir = Path(output_dir)
    audio, inputs, context, normalization = prepare_context(
        splits, class_names, split_config, seconds, output_dir / "context"
    )
    train_x, train_y = augmented_training_set(audio, inputs, context)
    val_x, val_y = inputs["validation"], audio["validation"]["labels"]
    shape = train_x.shape[1:]
    shared = {
        **context,
        "augmentation": "gain_noise",
        "augmentation_gain_db": [-3.0, 3.0],
        "augmentation_snr_db": [25.0, 35.0],
        "augmentation_seed": 42,
        "normalization_fit": "clean_training_only",
        "training_examples": len(train_y),
        "comparison": "cnn_vs_cnn_gru_same_data",
    }
    factories = {
        "cnn": lambda config: build_cnn(shape, len(class_names)),
        "cnn_gru": lambda config: build_cnn_gru(shape, len(class_names)),
    }
    rows, histories = [], {}
    for architecture in architectures:
        context_for_model = {**shared, "model_type": architecture.upper()}
        if architecture == "cnn_gru":
            context_for_model.update(
                time_reduction="frame_projection_then_gru",
                gru_units=32,
                projection_units=32,
            )
        table, run_histories, _ = train_experiments(
            train_x,
            train_y,
            val_x,
            val_y,
            class_names,
            [{"seed": seed, "architecture": architecture} for seed in seeds],
            model_factory=factories[architecture],
            run_name=lambda config, a=architecture: (
                f"{a.replace('_', '-')}-{seconds:g}s-gain_noise-seed{config['seed']}"
            ),
            output_dir=output_dir / architecture,
            context=context_for_model,
            normalization=normalization,
            feature_shape=shape,
            epochs=epochs,
            batch_size=32,
            wandb_enabled=architecture in wandb_architectures,
            use_tf_data=True,
            reuse_completed=True,
            verbose=0,
        )
        for result in table.to_dict("records"):
            result.update(
                context_seconds=seconds,
                config_path=str(
                    output_dir / architecture / f"{result['name']}-config.json"
                ),
            )
            rows.append(result)
        histories.update(run_histories)
    results = pd.DataFrame(rows).sort_values(["architecture", "seed"])
    results.to_csv(output_dir / "architecture_results.csv", index=False)
    return results.reset_index(drop=True), histories
