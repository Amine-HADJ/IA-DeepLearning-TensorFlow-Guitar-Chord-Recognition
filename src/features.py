"""Spectral representations and training-only standardization."""

import librosa
import numpy as np
import pandas as pd


def log_spectrogram(waveform, n_fft=2048, hop_length=512, center=False):
    spectrum = librosa.stft(
        waveform,
        n_fft=n_fft,
        hop_length=hop_length,
        window="hann",
        center=center,
    )
    return np.log1p(np.abs(spectrum)).astype(np.float32)


def prepare_spectrograms(audio_sets, n_fft=2048, hop_length=512):
    """Return raw features, normalized CNN inputs, and reusable statistics."""
    spectrograms = {
        name: np.stack(
            [
                log_spectrogram(waveform, n_fft, hop_length)
                for waveform in data["waveforms"]
            ]
        )
        for name, data in audio_sets.items()
    }
    mean = float(spectrograms["train"].mean(dtype=np.float64))
    std = float(spectrograms["train"].std(dtype=np.float64))
    if not np.isfinite(std) or std <= 1e-8:
        raise ValueError("Training spectrogram variance is too small.")
    inputs = {
        name: ((values - np.float32(mean)) / np.float32(std))[..., None]
        for name, values in spectrograms.items()
    }
    if not all(np.isfinite(values).all() for values in inputs.values()):
        raise ValueError("Non-finite standardized features.")
    summary = pd.DataFrame(
        [
            {
                "split": name,
                "shape": str(values.shape),
                "mean": float(values.mean()),
                "std": float(values.std()),
            }
            for name, values in inputs.items()
        ]
    )
    return spectrograms, inputs, {"train_mean": mean, "train_std": std}, summary


def sequence_features(waveform, sample_rate=22050, n_fft=2048, hop_length=512):
    """Preserve time alignment on a complete recording; no crop or stretch."""
    spectrum = librosa.stft(
        waveform,
        n_fft=n_fft,
        hop_length=hop_length,
        center=True,
    )
    magnitude = np.abs(spectrum)
    # Fixed reference tuning avoids estimating a separate tuning policy per clip.
    chroma = librosa.feature.chroma_stft(
        S=magnitude**2,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        tuning=0.0,
    ).astype(np.float32)
    return {
        "sample_rate": sample_rate,
        "hop_length": hop_length,
        "log_spectrogram": np.log1p(magnitude).astype(np.float32),
        "chroma": chroma,
        "times_s": librosa.frames_to_time(
            np.arange(chroma.shape[1]),
            sr=sample_rate,
            hop_length=hop_length,
        ),
        "frequencies_hz": librosa.fft_frequencies(sr=sample_rate, n_fft=n_fft),
    }


def mean_chroma_vectors(waveforms, sample_rate=22050):
    """Summarize each prepared clip by twelve pitch-class energies."""
    return np.stack(
        [
            sequence_features(waveform, sample_rate)["chroma"].mean(axis=1)
            for waveform in waveforms
        ]
    ).astype(np.float32)


def standardize_feature_vectors(feature_sets):
    """Fit per-feature statistics on train only, then transform all supplied sets."""
    train = np.asarray(feature_sets["train"], dtype=np.float32)
    if train.ndim != 2 or len(train) == 0 or not np.isfinite(train).all():
        raise ValueError("Training features must be a finite non-empty matrix.")
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std = np.where(std > 1e-8, std, 1.0).astype(np.float32)
    inputs = {
        name: ((np.asarray(values, dtype=np.float32) - mean) / std).astype(np.float32)
        for name, values in feature_sets.items()
    }
    if not all(np.isfinite(values).all() for values in inputs.values()):
        raise ValueError("Non-finite normalized features.")
    return inputs, {"mean": mean.tolist(), "std": std.tolist(), "fit_split": "train"}


def normalized_clip_inputs(waveforms, config):
    """Apply a saved representation and training statistics without fitting on evaluation data."""
    if (
        not np.isfinite([config["train_mean"], config["train_std"]]).all()
        or config["train_std"] <= 0
    ):
        raise ValueError("Invalid saved training normalization.")
    spectra = np.stack(
        [
            log_spectrogram(
                waveform, config["n_fft"], config["hop_length"], config["stft_center"]
            )
            for waveform in waveforms
        ]
    )
    return ((spectra - config["train_mean"]) / config["train_std"])[..., None].astype(
        np.float32
    )
