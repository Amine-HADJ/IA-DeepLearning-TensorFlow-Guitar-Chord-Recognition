"""Whole-recording evaluation with cached, annotation-independent CNN predictions."""

import hashlib
import json
from pathlib import Path

import pandas as pd

from .inference import decode_windows
from .prediction_cache import load_or_predict_windows
from .temporal_metrics import score_timeline, aggregate_temporal_metrics


def evaluate_temporal_model(
    model,
    sequence,
    model_config,
    model_path,
    output_dir,
    step_s=0.1,
    tolerance_s=0.2,
    batch_size=32,
    modes=None,
    evaluation_split="validation",
):
    """Validation by default; final test requires an explicit split and frozen caller."""
    if evaluation_split not in {"validation", "test"}:
        raise ValueError(
            "Only validation or explicitly requested test evaluation is allowed."
        )
    if sequence.empty or set(sequence["split"]) != {evaluation_split}:
        raise ValueError(f"Expected complete {evaluation_split} sequences only.")
    expected_players = set(model_config["split"]["guitarists"][evaluation_split])
    if set(sequence["guitarist_id"]) != expected_players:
        raise ValueError(
            f"{evaluation_split} guitarists differ from the fixed experiment split."
        )
    output_dir = Path(output_dir)
    cache_dir = output_dir / "windows"
    cache_dir.mkdir(parents=True, exist_ok=True)
    modes = modes or {
        "raw": dict(
            min_score=0.0, min_margin=0.0, smoothing_frames=1, silence_rms=1e-4
        ),
        "filtered": dict(
            min_score=0.6, min_margin=0.1, smoothing_frames=3, silence_rms=1e-4
        ),
    }
    classes = model_config["classes"]
    model_digest = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
    results, timelines, audio_digests = [], [], {}
    for recording_id, reference in sequence.groupby("recording_id", sort=True):
        reference = reference.sort_values("start_s")
        if reference["microphone_path"].nunique() != 1:
            raise ValueError("Each recording must have exactly one microphone file.")
        path = Path(reference["microphone_path"].iloc[0])
        windows, probabilities, duration, audio_digest = load_or_predict_windows(
            model,
            path,
            model_config,
            model_digest,
            cache_dir,
            recording_id,
            step_s,
            batch_size,
        )
        audio_digests[recording_id] = audio_digest
        for mode, decoding in modes.items():
            predicted = decode_windows(
                windows, probabilities, duration, classes, **decoding
            )
            metrics = score_timeline(reference, predicted, duration, tolerance_s)
            results.append(
                {
                    "mode": mode,
                    "recording_id": recording_id,
                    "windows": len(windows),
                    **metrics,
                }
            )
            timelines.append(predicted.assign(recording_id=recording_id, mode=mode))
    records = pd.DataFrame(results)
    timelines = pd.concat(timelines, ignore_index=True)
    summary = pd.DataFrame(
        [
            {"mode": mode, **aggregate_temporal_metrics(frame)}
            for mode, frame in records.groupby("mode", sort=False)
        ]
    ).set_index("mode")
    config = {
        "model_name": Path(model_path).name,
        "model_sha256": model_digest,
        "model_configuration": model_config,
        "audio_sha256": audio_digests,
        "evaluation_split": evaluation_split,
        "recordings": len(audio_digests),
        "step_s": step_s,
        "window_seconds": model_config["clip_duration_seconds"],
        "window_alignment": "centered_zero_pad_outside_audio",
        "boundary_tolerance_s": tolerance_s,
        "modes": modes,
        "aggregation": "sum_durations_and_one_to_one_matches_before_ratios",
    }
    records.to_csv(output_dir / "recording_metrics.csv", index=False)
    timelines.to_csv(output_dir / "predicted_timelines.csv", index=False)
    summary.to_csv(output_dir / "summary.csv")
    (output_dir / "evaluation_config.json").write_text(json.dumps(config, indent=2))
    return records, summary, timelines, config
