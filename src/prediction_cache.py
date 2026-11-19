"""Reusable, checked window-prediction cache for neural and hybrid evaluations."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .inference import predict_audio_windows

WINDOW_COLUMNS = ["center_s", "start_s", "end_s", "padding_fraction", "rms"]


def load_or_predict_windows(
    model,
    path,
    config,
    model_digest,
    cache_dir,
    recording_id,
    step_s=0.1,
    batch_size=32,
):
    """Cache audio-only predictions; do not include annotation-derived features."""
    if "/" in recording_id or "\\" in recording_id or recording_id in {"", ".", ".."}:
        raise ValueError("Recording identifiers cannot contain path separators.")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    audio_digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    cache_config = {
        "model_sha256": model_digest,
        "audio_sha256": audio_digest,
        "preprocessing": config,
        "step_s": step_s,
        "window_alignment": "centered_zero_pad_outside_audio_v1",
    }
    archive_path, config_path = (
        cache_dir / f"{recording_id}.npz",
        cache_dir / f"{recording_id}.json",
    )
    if (
        archive_path.exists()
        and config_path.exists()
        and json.loads(config_path.read_text()) == cache_config
    ):
        with np.load(archive_path, allow_pickle=False) as saved:
            windows = pd.DataFrame({key: saved[key] for key in WINDOW_COLUMNS})
            probabilities, duration = saved["probabilities"], float(saved["duration_s"])
    else:
        print(f"Predicting complete audio: {recording_id}", flush=True)
        windows, probabilities, duration = predict_audio_windows(
            model, path, config, step_s, batch_size
        )
        np.savez_compressed(
            archive_path,
            probabilities=probabilities,
            duration_s=duration,
            **{key: windows[key].to_numpy() for key in WINDOW_COLUMNS},
        )
        config_path.write_text(json.dumps(cache_config, indent=2))
    return windows, probabilities, duration, audio_digest
