"""Label-preserving gain and noise augmentation for training waveforms only."""

import numpy as np


def augment_waveforms(waveforms, seed=42, gain_db=(-3.0, 3.0), snr_db=(25.0, 35.0)):
    """Keep duration/pitch unchanged; silence stays silent instead of acquiring a label."""
    audio = np.asarray(waveforms, dtype=np.float32)
    if audio.ndim != 2 or not np.isfinite(audio).all() or not len(audio):
        raise ValueError("Expected a finite matrix of equally sized training clips.")
    if (
        not np.isfinite([*gain_db, *snr_db]).all()
        or gain_db[0] > gain_db[1]
        or not 0 < snr_db[0] <= snr_db[1]
    ):
        raise ValueError("Invalid gain or signal-to-noise ranges.")
    rng = np.random.default_rng(seed)
    gain = 10 ** (rng.uniform(*gain_db, size=(len(audio), 1)) / 20)
    signal = audio * gain
    rms = np.sqrt(np.mean(signal.astype(np.float64) ** 2, axis=1, keepdims=True))
    noise_rms = rms / 10 ** (rng.uniform(*snr_db, size=rms.shape) / 20)
    noise = rng.normal(size=audio.shape)
    noise /= np.maximum(np.sqrt(np.mean(noise**2, axis=1, keepdims=True)), 1e-12)
    return (signal + noise * noise_rms).astype(np.float32)
