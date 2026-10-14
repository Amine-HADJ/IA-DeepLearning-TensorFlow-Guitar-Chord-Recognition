"""Whole-recording validation with cached, annotation-independent CNN predictions."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .inference import predict_audio_windows, decode_windows
from .temporal_metrics import score_timeline, aggregate_temporal_metrics


def evaluate_temporal_model(model, sequence, model_config, model_path, output_dir,
                            step_s=.1, tolerance_s=.2, batch_size=32):
    """Evaluate all validation recordings; never crop to supported annotations."""
    if sequence.empty or set(sequence['split']) != {'validation'}:
        raise ValueError("This experiment accepts full validation sequences only.")
    expected_players = set(model_config['split']['guitarists']['validation'])
    if set(sequence['guitarist_id']) != expected_players:
        raise ValueError("Validation guitarists differ from the fixed experiment split.")
    output_dir = Path(output_dir)
    cache_dir = output_dir / 'windows'
    cache_dir.mkdir(parents=True, exist_ok=True)
    modes = {
        'raw': dict(min_score=0., min_margin=0., smoothing_frames=1, silence_rms=1e-4),
        'filtered': dict(min_score=.6, min_margin=.1, smoothing_frames=3, silence_rms=1e-4),
    }
    classes = model_config['classes']
    model_digest = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
    results, timelines, audio_digests = [], [], {}
    for recording_id, reference in sequence.groupby('recording_id', sort=True):
        if '/' in recording_id or '\\' in recording_id:
            raise ValueError("Recording identifiers cannot contain path separators.")
        reference = reference.sort_values('start_s')
        if reference['microphone_path'].nunique() != 1:
            raise ValueError("Each recording must have exactly one microphone file.")
        path = Path(reference['microphone_path'].iloc[0])
        audio_digest = hashlib.sha256(path.read_bytes()).hexdigest()
        audio_digests[recording_id] = audio_digest
        cache_config = {'model_sha256': model_digest, 'audio_sha256': audio_digest,
                        'preprocessing': model_config, 'step_s': step_s,
                        'window_alignment': 'centered_zero_pad_outside_audio_v1'}
        archive_path = cache_dir / f'{recording_id}.npz'
        config_path = cache_dir / f'{recording_id}.json'
        if archive_path.exists() and config_path.exists() and json.loads(config_path.read_text()) == cache_config:
            with np.load(archive_path, allow_pickle=False) as saved:
                windows = pd.DataFrame({key: saved[key] for key in ['center_s','start_s','end_s','padding_fraction','rms']})
                probabilities, duration = saved['probabilities'], float(saved['duration_s'])
        else:
            print(f'Predicting complete validation audio: {recording_id}', flush=True)
            windows, probabilities, duration = predict_audio_windows(model, path, model_config, step_s, batch_size)
            np.savez_compressed(archive_path, probabilities=probabilities, duration_s=duration,
                                **{key: windows[key].to_numpy() for key in ['center_s','start_s','end_s','padding_fraction','rms']})
            config_path.write_text(json.dumps(cache_config, indent=2))
        for mode, decoding in modes.items():
            predicted = decode_windows(windows, probabilities, duration, classes, **decoding)
            metrics = score_timeline(reference, predicted, duration, tolerance_s)
            results.append({'mode': mode, 'recording_id': recording_id, 'windows': len(windows), **metrics})
            timelines.append(predicted.assign(recording_id=recording_id, mode=mode))
    records = pd.DataFrame(results)
    timelines = pd.concat(timelines, ignore_index=True)
    summary = pd.DataFrame([
        {'mode': mode, **aggregate_temporal_metrics(frame)} for mode, frame in records.groupby('mode', sort=False)
    ]).set_index('mode')
    config = {'model_name': Path(model_path).name, 'model_sha256': model_digest,
              'model_configuration': model_config, 'audio_sha256': audio_digests,
              'evaluation_split': 'validation', 'recordings': len(audio_digests),
              'step_s': step_s, 'window_seconds': model_config['clip_duration_seconds'],
              'window_alignment': 'centered_zero_pad_outside_audio',
              'boundary_tolerance_s': tolerance_s, 'modes': modes,
              'aggregation': 'sum_durations_and_one_to_one_matches_before_ratios'}
    records.to_csv(output_dir / 'recording_metrics.csv', index=False)
    timelines.to_csv(output_dir / 'predicted_timelines.csv', index=False)
    summary.to_csv(output_dir / 'summary.csv')
    (output_dir / 'evaluation_config.json').write_text(json.dumps(config, indent=2))
    return records, summary, timelines, config
