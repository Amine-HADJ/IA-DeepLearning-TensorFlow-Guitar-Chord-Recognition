"""Audio-only hybrid inference; no annotations or reference boundaries are accepted."""

import numpy as np
import pandas as pd

from .audio import load_audio
from .features import mean_chroma_vectors
from .hybrid import score_musical_profiles, combine_evidence, explain_window
from .inference import (
    centered_clip,
    predict_audio_windows,
    predict_audio_timeline,
    decode_windows,
)


def window_chroma_profiles(path, windows, config):
    """Use exactly the centered/padded waveform support of each neural decision."""
    audio = load_audio(path, config["sample_rate"])
    n_samples = round(config["sample_rate"] * config["clip_duration_seconds"])
    clips = np.stack(
        [
            centered_clip(audio, round(center * config["sample_rate"]), n_samples)[0]
            for center in windows.center_s
        ]
    )
    return mean_chroma_vectors(clips, config["sample_rate"])


def predict_hybrid_timeline(
    model,
    path,
    model_config,
    decoder,
    alpha=0.25,
    temperature=0.05,
    min_cosine=0.6,
    return_explanations=False,
):
    """Return an estimated timeline and optional, explicitly theoretical rule traces."""
    if alpha == 0 and not return_explanations:
        return predict_audio_timeline(model, path, model_config, **decoder)
    windows, neural, duration = predict_audio_windows(
        model, path, model_config, step_s=decoder["step_s"]
    )
    profiles = window_chroma_profiles(path, windows, model_config)
    cosine, affinities = score_musical_profiles(
        profiles, model_config["classes"], temperature
    )
    weights, allowed = combine_evidence(neural, affinities, cosine, alpha, min_cosine)
    decoding = {key: value for key, value in decoder.items() if key != "step_s"}
    timeline = decode_windows(
        windows,
        weights,
        duration,
        model_config["classes"],
        evidence_mask=allowed,
        **decoding,
    )
    if not return_explanations:
        return timeline
    traces = pd.DataFrame(
        [
            {
                "center_s": window.center_s,
                **explain_window(
                    profiles[i],
                    neural[i],
                    affinities[i],
                    cosine[i],
                    model_config["classes"],
                    alpha,
                    min_cosine,
                ),
            }
            for i, window in enumerate(windows.itertuples())
        ]
    )
    return timeline, traces
