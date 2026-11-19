"""Offline, centered sliding-window inference using the trained CNN configuration."""

import numpy as np
import pandas as pd

from .audio import load_audio
from .features import log_spectrogram
from .segmentation import probabilities_to_timeline


def centered_clip(audio, center_sample, n_samples):
    """Keep the requested center fixed, padding outside the recording with zeros."""
    start = center_sample - n_samples // 2
    end = start + n_samples
    left, right = max(0, start), min(len(audio), end)
    segment = audio[left:right]
    clip = np.pad(segment, (max(0, -start), max(0, end - len(audio))))
    rms = float(np.sqrt(np.mean(segment.astype(np.float64) ** 2)))
    return clip.astype(np.float32), 1 - len(segment) / n_samples, rms


def predict_audio_windows(model, path, config, step_s=0.1, batch_size=32):
    """Infer every centered window from audio alone; never accept reference labels."""
    sr, window_s = config["sample_rate"], config["clip_duration_seconds"]
    if (
        not np.isfinite(
            [sr, window_s, step_s, config["train_mean"], config["train_std"]]
        ).all()
        or sr <= 0
        or window_s <= 0
        or not 0 < step_s <= window_s
        or config["train_std"] <= 0
        or batch_size < 1
    ):
        raise ValueError("Invalid audio inference settings.")
    class_to_id = config["class_to_id"]
    classes = [
        label for label, _ in sorted(class_to_id.items(), key=lambda item: item[1])
    ]
    if sorted(class_to_id.values()) != list(range(len(classes))) or len(classes) < 2:
        raise ValueError("Class indices must form a contiguous vocabulary.")
    if "classes" in config and config["classes"] != classes:
        raise ValueError("Model and preprocessing class orders disagree.")
    audio = load_audio(path, sr)
    duration = len(audio) / sr
    n_samples = round(window_s * sr)
    if n_samples < config["n_fft"]:
        raise ValueError("The configured clip is shorter than one STFT frame.")
    expected_shape = (
        config["n_fft"] // 2 + 1,
        1 + (n_samples - config["n_fft"]) // config["hop_length"],
        1,
    )
    if config["stft_center"]:
        expected_shape = (expected_shape[0], 1 + n_samples // config["hop_length"], 1)
    model_shape = getattr(model, "input_shape", None)
    if model_shape is not None and tuple(model_shape[1:]) != expected_shape:
        raise ValueError(
            "Window duration/STFT settings differ from the trained model geometry."
        )
    # Partition the audio at step-sized cells; use their midpoints as CNN centers.
    starts = np.arange(0.0, duration, step_s)
    ends = np.minimum(starts + step_s, duration)
    centers = (starts + ends) / 2
    rows, predictions = [], []
    for offset in range(0, len(centers), batch_size):
        batch = []
        for index in range(offset, min(offset + batch_size, len(centers))):
            center = centers[index]
            clip, padding, rms = centered_clip(audio, round(center * sr), n_samples)
            spectrum = log_spectrogram(
                clip, config["n_fft"], config["hop_length"], config["stft_center"]
            )
            batch.append(
                ((spectrum - config["train_mean"]) / config["train_std"])[..., None]
            )
            rows.append(
                {
                    "center_s": center,
                    "start_s": max(0.0, center - window_s / 2),
                    "end_s": min(duration, center + window_s / 2),
                    "padding_fraction": padding,
                    "rms": rms,
                }
            )
        probabilities = np.asarray(
            model.predict(np.stack(batch).astype(np.float32), verbose=0)
        )
        if probabilities.shape != (len(batch), len(classes)):
            raise ValueError(
                "Model output shape differs from the configured vocabulary."
            )
        predictions.append(probabilities)
    probabilities = np.concatenate(predictions)
    windows = pd.DataFrame(rows)
    windows["softmax_score"] = probabilities.max(axis=1)
    windows["predicted_chord"] = [classes[i] for i in probabilities.argmax(axis=1)]
    return windows, probabilities, duration


def decode_windows(
    windows,
    probabilities,
    duration_s,
    class_names,
    min_score=0.6,
    min_margin=0.1,
    smoothing_frames=3,
    silence_rms=1e-4,
    evidence_mask=None,
):
    """Smooth scores, abstain when ambiguous/inactive, then group consecutive labels."""
    if not np.isfinite(silence_rms) or silence_rms < 0:
        raise ValueError("The silence threshold must be finite and non-negative.")
    active = windows["rms"].to_numpy() > silence_rms
    if evidence_mask is not None:
        evidence_mask = np.asarray(evidence_mask, dtype=bool)
        if evidence_mask.shape != active.shape:
            raise ValueError("Harmonic evidence and windows are not aligned.")
        active &= evidence_mask
    return probabilities_to_timeline(
        probabilities,
        windows["center_s"].to_numpy(),
        duration_s,
        class_names,
        min_score,
        min_margin,
        smoothing_frames,
        active_mask=active,
    )


def predict_audio_timeline(
    model,
    path,
    config,
    step_s=0.1,
    batch_size=32,
    min_score=0.6,
    min_margin=0.1,
    smoothing_frames=3,
    silence_rms=1e-4,
    return_windows=False,
):
    """Return start/end/chord/score over the whole recording, including unknown regions."""
    windows, probabilities, duration = predict_audio_windows(
        model, path, config, step_s, batch_size
    )
    classes = [
        name
        for name, _ in sorted(config["class_to_id"].items(), key=lambda item: item[1])
    ]
    timeline = decode_windows(
        windows,
        probabilities,
        duration,
        classes,
        min_score,
        min_margin,
        smoothing_frames,
        silence_rms,
    )
    return (timeline, windows) if return_windows else timeline
