"""Comparable neural, rule-only, and hybrid evaluation on complete validation recordings."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .hybrid import score_musical_profiles, combine_evidence, explain_window
from .inference import decode_windows
from .hybrid_inference import window_chroma_profiles
from .prediction_cache import load_or_predict_windows
from .temporal_metrics import score_timeline, aggregate_temporal_metrics

HYBRID_VARIANTS = {"cnn": 0.0, "symbolic": 1.0, "hybrid_025": 0.25, "hybrid_050": 0.5}


def _window_profiles(
    path, windows, model_config, audio_digest, output_dir, recording_id
):
    """Use the same padded audio windows as the CNN; cache is independent of labels."""
    output_dir.mkdir(parents=True, exist_ok=True)
    descriptor = {
        "audio_sha256": audio_digest,
        "sample_rate": model_config["sample_rate"],
        "window_s": model_config["clip_duration_seconds"],
        "centers_sha256": hashlib.sha256(
            windows.center_s.to_numpy().tobytes()
        ).hexdigest(),
        "representation": "mean_chroma_stft_2048_512_center_true_tuning_zero_v1",
    }
    config_path, values_path = (
        output_dir / f"{recording_id}.json",
        output_dir / f"{recording_id}.npy",
    )
    if (
        config_path.exists()
        and values_path.exists()
        and json.loads(config_path.read_text()) == descriptor
    ):
        return np.load(values_path, allow_pickle=False)
    profiles = window_chroma_profiles(path, windows, model_config)
    np.save(values_path, profiles, allow_pickle=False)
    config_path.write_text(json.dumps(descriptor, indent=2))
    return profiles


def evaluate_hybrid(
    model,
    sequence,
    model_config,
    model_path,
    decoder,
    output_dir,
    neural_cache_dir,
    temperature=0.05,
    min_cosine=0.6,
):
    """Keep the same model, recordings, class vocabulary, windows, and decoder for all variants."""
    if sequence.empty or set(sequence["split"]) != {"validation"}:
        raise ValueError("Hybrid tuning is restricted to validation sequences.")
    if set(sequence.guitarist_id) != set(
        model_config["split"]["guitarists"]["validation"]
    ):
        raise ValueError("Unexpected validation guitarists.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_digest = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
    rows, timelines, explanations = [], [], []
    for recording_id, reference in sequence.groupby("recording_id", sort=True):
        reference = reference.sort_values("start_s")
        path = reference.microphone_path.iloc[0]
        windows, neural, duration, audio_digest = load_or_predict_windows(
            model,
            path,
            model_config,
            model_digest,
            neural_cache_dir,
            recording_id,
            step_s=decoder["step_s"],
        )
        profiles = _window_profiles(
            path,
            windows,
            model_config,
            audio_digest,
            output_dir / "profiles",
            recording_id,
        )
        cosine, affinities = score_musical_profiles(
            profiles, model_config["classes"], temperature
        )
        for name, alpha in HYBRID_VARIANTS.items():
            weights, allowed = combine_evidence(
                neural, affinities, cosine, alpha, min_cosine
            )
            decoding = {key: value for key, value in decoder.items() if key != "step_s"}
            predicted = decode_windows(
                windows,
                weights,
                duration,
                model_config["classes"],
                evidence_mask=allowed,
                **decoding,
            )
            rows.append(
                {
                    "variant": name,
                    "recording_id": recording_id,
                    "alpha": alpha,
                    "vetoed_windows": int((~allowed).sum()),
                    **score_timeline(reference, predicted, duration),
                }
            )
            timelines.append(predicted.assign(variant=name, recording_id=recording_id))
            # Bounded, deterministic traces, including disagreements when available.
            if alpha == 0.25:
                disagreements = np.flatnonzero(
                    neural.argmax(axis=1) != affinities.argmax(axis=1)
                )
                sample = np.unique(np.r_[0, disagreements[:2]])
                for index in sample:
                    trace = explain_window(
                        profiles[index],
                        neural[index],
                        affinities[index],
                        cosine[index],
                        model_config["classes"],
                        alpha,
                        min_cosine,
                    )
                    explanations.append(
                        {
                            "recording_id": recording_id,
                            "center_s": windows.center_s.iloc[index],
                            **trace,
                        }
                    )
    records = pd.DataFrame(rows)
    timeline_table = pd.concat(timelines, ignore_index=True)
    traces = pd.DataFrame(explanations)
    summary = pd.DataFrame(
        [
            {
                "variant": name,
                "alpha": HYBRID_VARIANTS[name],
                **aggregate_temporal_metrics(frame),
            }
            for name, frame in records.groupby("variant", sort=False)
        ]
    ).set_index("variant")
    config = {
        "model_sha256": model_digest,
        "model_config": model_config,
        "decoder": decoder,
        "variants": HYBRID_VARIANTS,
        "affinity_temperature": temperature,
        "harmonic_veto_min_cosine": min_cosine,
        "evaluation_split": "validation",
        "vocabulary": model_config["classes"],
        "boundary_tolerance_s": 0.2,
        "meaning": "convex score fusion and explicit low-harmonic-support veto; no calibrated confidence",
    }
    records.to_csv(output_dir / "recording_metrics.csv", index=False)
    summary.to_csv(output_dir / "summary.csv")
    timeline_table.to_csv(output_dir / "timelines.csv", index=False)
    traces.to_csv(output_dir / "explanations.csv", index=False)
    (output_dir / "evaluation_config.json").write_text(json.dumps(config, indent=2))
    return records, summary, timeline_table, traces, config


def evaluate_hybrid_clips(model, segments, config, temperature=0.05, min_cosine=0.6):
    """Same isolated validation intervals and context for every method, no statistics refitted."""
    from sklearn.metrics import accuracy_score, f1_score
    from .audio import prepare_audio_sets
    from .features import normalized_clip_inputs, mean_chroma_vectors

    if set(segments["split"]) != {"validation"}:
        raise ValueError("Only validation clips may be compared here.")
    audio_sets, _ = prepare_audio_sets(
        {"validation": segments}, config["sample_rate"], config["clip_duration_seconds"]
    )
    waveforms, labels = (
        audio_sets["validation"]["waveforms"],
        audio_sets["validation"]["labels"],
    )
    inputs = normalized_clip_inputs(waveforms, config)
    neural = model.predict(inputs, verbose=0)
    cosine, affinities = score_musical_profiles(
        mean_chroma_vectors(waveforms, config["sample_rate"]),
        config["classes"],
        temperature,
    )
    results = []
    for variant, alpha in HYBRID_VARIANTS.items():
        weights, allowed = combine_evidence(
            neural, affinities, cosine, alpha, min_cosine
        )
        predicted = np.where(allowed, weights.argmax(axis=1), -1)
        results.append(
            {
                "variant": variant,
                "alpha": alpha,
                "clip_accuracy": accuracy_score(labels, predicted),
                "clip_macro_f1": f1_score(
                    labels,
                    predicted,
                    labels=range(len(config["classes"])),
                    average="macro",
                    zero_division=0,
                ),
                "prediction_coverage": float(allowed.mean()),
                "clips": len(labels),
            }
        )
    return pd.DataFrame(results).set_index("variant")
