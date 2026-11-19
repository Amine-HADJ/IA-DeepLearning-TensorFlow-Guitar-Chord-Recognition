"""Audio loading, resampling, and fixed-duration excerpts."""

import librosa
import numpy as np
import pandas as pd
import soundfile as sf


def load_audio(path, sample_rate=22050, start_s=0.0, end_s=None):
    """Read only the requested interval, downmix, and resample."""
    info = sf.info(str(path))
    stop = (
        info.frames
        if end_s is None
        else min(info.frames, round(end_s * info.samplerate))
    )
    start = max(0, round(start_s * info.samplerate))
    if stop <= start:
        raise ValueError(f"Empty audio interval: {path}")
    audio, original_sr = sf.read(
        str(path),
        start=start,
        stop=stop,
        dtype="float32",
        always_2d=True,
    )
    audio = audio.mean(axis=1)
    if not np.isfinite(audio).all():
        raise ValueError(f"Non-finite audio samples: {path}")
    if original_sr != sample_rate:
        audio = librosa.resample(audio, orig_sr=original_sr, target_sr=sample_rate)
    return audio.astype(np.float32)


def fixed_clip(audio, n_samples):
    """Center-crop long audio and pad short audio without stretching it."""
    if n_samples <= 0 or len(audio) == 0:
        raise ValueError("Audio and target length must be non-empty.")
    offset = max(0, (len(audio) - n_samples) // 2)
    clip = audio[offset : offset + n_samples]
    padding = (n_samples - len(clip)) / n_samples
    return np.pad(clip, (0, n_samples - len(clip))).astype(np.float32), padding


def prepare_audio_sets(splits, sample_rate=22050, duration_s=2.0, capture="microphone"):
    """Keep one fixed-duration clip per selected annotated interval."""
    n_samples = round(sample_rate * duration_s)
    audio_sets, summary = {}, []
    for name, dataframe in splits.items():
        clips, padding = [], []
        for row in dataframe.itertuples(index=False):
            audio = load_audio(
                getattr(row, f"{capture}_path"),
                sample_rate,
                row.start_s,
                row.end_s,
            )
            clip, fraction = fixed_clip(audio, n_samples)
            clips.append(clip)
            padding.append(fraction)
        waveforms = np.stack(clips)
        labels = dataframe["class_id"].to_numpy(dtype=np.int32)
        if waveforms.shape != (len(labels), n_samples):
            raise ValueError("Audio and label shapes do not match.")
        audio_sets[name] = {
            "waveforms": waveforms,
            "labels": labels,
            "padding_fraction": np.asarray(padding),
        }
        summary.append(
            {
                "split": name,
                "clips": len(clips),
                "samples_per_clip": n_samples,
                "padded_clips": np.count_nonzero(padding),
                "mean_padding_percent": np.mean(padding) * 100,
            }
        )
    return audio_sets, pd.DataFrame(summary)
