"""Sliding-window inference for a future trained softmax CNN."""

import numpy as np

from .audio import fixed_clip, load_audio
from .features import log_spectrogram
from .segmentation import probabilities_to_timeline


def predict_audio_timeline(model, path, config, step_s=.1, batch_size=32,
                           min_score=.6, min_margin=.1, smoothing_frames=3):
    """Use exactly the feature geometry and statistics learned during training."""
    sr = config["sample_rate"]
    window_s = config["clip_duration_seconds"]
    if step_s <= 0 or window_s <= 0 or config["train_std"] <= 0:
        raise ValueError("Invalid inference settings.")
    audio = load_audio(path, sr)
    duration_s = len(audio) / sr
    starts = np.arange(0, duration_s, step_s)
    probabilities, centers = [], []
    for offset in range(0, len(starts), batch_size):
        inputs = []
        for start in starts[offset:offset + batch_size]:
            end = min(start + window_s, duration_s)
            clip, _ = fixed_clip(audio[round(start * sr):round(end * sr)], round(window_s * sr))
            spec = log_spectrogram(clip, config["n_fft"], config["hop_length"], config["stft_center"])
            inputs.append(((spec - config["train_mean"]) / config["train_std"])[..., None])
            centers.append((start + end) / 2)
        batch = np.stack(inputs).astype(np.float32)
        probabilities.append(model.predict(batch, verbose=0))
    class_names = [name for name, _ in sorted(config["class_to_id"].items(), key=lambda item: item[1])]
    return probabilities_to_timeline(
        np.concatenate(probabilities), centers, duration_s, class_names,
        min_score, min_margin, smoothing_frames,
    )
