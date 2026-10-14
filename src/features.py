"""Audio features (CQT), on-disk feature cache and TensorFlow input pipeline.

Every window of the table built by src/data.py becomes a log-magnitude
constant-Q spectrogram of shape (CQT_N_BINS, N_FRAMES) = (216, 43): pitch on
the first axis (3 bins per semitone, C2 to C8), time on the second (1 s).

Run from the repository root to compute and cache the features:

    python -m src.features
"""

from __future__ import annotations

import hashlib
import json

import librosa
import numpy as np
import tensorflow as tf

from src.config import (
    BATCH_SIZE,
    CACHE_DIR,
    CQT_BINS_PER_OCTAVE,
    CQT_FMIN_NOTE,
    CQT_N_BINS,
    HOP_LENGTH,
    PITCH_SHIFT_MAX,
    PITCH_SHIFT_MIN,
    RANDOM_SEED,
    SAMPLE_RATE,
    WINDOW_SECONDS,
)
from src.data import (
    AUDIO_SOURCES,
    PC_COLUMNS,
    comp_tracks,
    load_guitarset,
    load_track_audio,
    load_window_index,
)

N_FRAMES = int(round(WINDOW_SECONDS * SAMPLE_RATE / HOP_LENGTH))  # 43 frames per window
BINS_PER_SEMITONE = CQT_BINS_PER_OCTAVE // 12                     # 3
DB_RANGE = 80.0  # dynamic range kept below the loudest bin of a window
META_JSON = CACHE_DIR / "cqt_meta.json"


def cqt_path(source: str):
    return CACHE_DIR / f"cqt_{source}.npy"


# ---------------------------------------------------------------------------
# Feature computation
# ---------------------------------------------------------------------------

def compute_cqt(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Magnitude constant-Q transform, shape (CQT_N_BINS, n_frames)."""
    cqt = librosa.cqt(
        audio, sr=sr, hop_length=HOP_LENGTH,
        fmin=librosa.note_to_hz(CQT_FMIN_NOTE),
        n_bins=CQT_N_BINS, bins_per_octave=CQT_BINS_PER_OCTAVE,
    )
    return np.abs(cqt).astype(np.float32)


def normalize_window(magnitude: np.ndarray) -> np.ndarray:
    """Log-compress a window into [0, 1], relative to its own loudest bin.

    1 = the loudest bin of the window, 0 = 80 dB below it (or quieter).
    Normalising per window removes the recording level (microphone vs pickup,
    playing loud vs soft), so the network only sees the spectral shape.
    Digital silence stays all zeros.
    """
    peak = float(magnitude.max())
    if peak < 1e-8:
        return np.zeros_like(magnitude, dtype=np.float32)
    db = librosa.amplitude_to_db(magnitude, ref=peak, top_db=DB_RANGE)
    return ((db + DB_RANGE) / DB_RANGE).astype(np.float32)


def slice_window(track_cqt: np.ndarray, start: float) -> np.ndarray:
    """Cut N_FRAMES frames starting at `start` seconds (zero-padded at the end)."""
    first = int(round(start * SAMPLE_RATE / HOP_LENGTH))
    window = track_cqt[:, first:first + N_FRAMES]
    if window.shape[1] < N_FRAMES:
        window = np.pad(window, ((0, 0), (0, N_FRAMES - window.shape[1])))
    return window


def features_from_audio(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Features for a new recording (demo): the last full window of the clip.

    The lowest CQT bins use long analysis filters (close to 1 s at C2), so the
    clip should be at least ~2 s long for the last window to be clean.
    """
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
    track_cqt = compute_cqt(audio)
    start_frame = max(track_cqt.shape[1] - N_FRAMES, 0)
    return normalize_window(slice_window(track_cqt, start_frame * HOP_LENGTH / SAMPLE_RATE))


def chroma_from_features(features: np.ndarray) -> np.ndarray:
    """Fold CQT windows (n, bins, frames) into 12-value chroma vectors (n, 12).

    Averages over time, groups the 3 bins of each semitone (centred on the
    semitone), then sums all octaves of the same note. Used by the template
    baseline and the MLP. Each vector is scaled so that its maximum is 1.
    """
    spectrum = np.asarray(features, dtype=np.float32).mean(axis=-1)       # (n, bins)
    # Roll by one bin so each group of 3 is centred on a semitone: (-1/3, 0, +1/3).
    spectrum = np.roll(spectrum, 1, axis=-1)
    n_octaves = CQT_N_BINS // CQT_BINS_PER_OCTAVE
    chroma = spectrum.reshape(len(spectrum), n_octaves, 12, BINS_PER_SEMITONE).sum(axis=(1, 3))
    peak = chroma.max(axis=1, keepdims=True)
    return np.divide(chroma, peak, out=np.zeros_like(chroma), where=peak > 0)


# ---------------------------------------------------------------------------
# Cache on disk (one array per audio source, rows aligned with windows.csv)
# ---------------------------------------------------------------------------

def _settings(table) -> dict:
    """Everything the cached features depend on; a change invalidates the cache."""
    ids = (table["track_id"] + "@" + table["start"].astype(str)).str.cat(sep="|")
    return {
        "sample_rate": SAMPLE_RATE, "hop_length": HOP_LENGTH, "fmin": CQT_FMIN_NOTE,
        "n_bins": CQT_N_BINS, "bins_per_octave": CQT_BINS_PER_OCTAVE,
        "n_frames": N_FRAMES, "db_range": DB_RANGE, "n_windows": len(table),
        "windows_hash": hashlib.md5(ids.encode()).hexdigest(),
    }


def build_cache(sources=AUDIO_SOURCES, force: bool = False) -> None:
    """Compute the CQT of every window for each audio source and save it as float16."""
    table = load_window_index()
    settings = _settings(table)
    if (not force and META_JSON.is_file() and json.loads(META_JSON.read_text()) == settings
            and all(cqt_path(s).is_file() for s in sources)):
        print("Feature cache is up to date.")
        return

    tracks = comp_tracks(load_guitarset())
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for source in sources:
        features = np.zeros((len(table), CQT_N_BINS, N_FRAMES), dtype=np.float16)
        groups = table.groupby("track_id", sort=False)
        for i, (track_id, rows) in enumerate(groups, start=1):
            track_cqt = compute_cqt(load_track_audio(tracks[track_id], source))
            for row, start in zip(rows.index, rows["start"]):
                features[row] = normalize_window(slice_window(track_cqt, start))
            if i % 30 == 0 or i == groups.ngroups:
                print(f"  {source}: {i}/{groups.ngroups} tracks")
        np.save(cqt_path(source), features)
        print(f"Saved {cqt_path(source)}  shape={features.shape}")
    META_JSON.write_text(json.dumps(settings, indent=2))


def load_features(source: str = "mix") -> np.ndarray:
    """Load cached features (memory-mapped: only the rows used are read)."""
    table = load_window_index()
    if not META_JSON.is_file() or json.loads(META_JSON.read_text()) != _settings(table):
        raise RuntimeError("Feature cache missing or outdated: run 'python -m src.features'.")
    return np.load(cqt_path(source), mmap_mode="r")


# ---------------------------------------------------------------------------
# Labels and splits
# ---------------------------------------------------------------------------

def labels_from_table(table) -> tuple[np.ndarray, np.ndarray]:
    """Note targets (n, 12) in {0, 1} and bass targets (n,) in 0..11, -1 = no note."""
    notes = table[PC_COLUMNS].to_numpy(dtype=np.float32)
    bass = table["bass_pc"].to_numpy(dtype=np.int32)
    return notes, bass


def load_split(split: str, sources=("mix",)):
    """Features, labels and table rows of one split, for one or several audio sources.

    Using both sources for training doubles the data with a second "microphone"
    view of the same performances (they stay in the same split, so no leakage).
    """
    table = load_window_index()
    rows = table[table["split"] == split]
    notes, bass = labels_from_table(rows)
    features = [np.asarray(load_features(s)[rows.index.to_numpy()]) for s in sources]
    tables = [rows.assign(source=s) for s in sources]
    import pandas as pd
    return (np.concatenate(features), np.tile(notes, (len(sources), 1)),
            np.tile(bass, len(sources)), pd.concat(tables, ignore_index=True))


# ---------------------------------------------------------------------------
# TensorFlow input pipeline
# ---------------------------------------------------------------------------

def pitch_shift(x, notes, bass, min_shift=PITCH_SHIFT_MIN, max_shift=PITCH_SHIFT_MAX):
    """Random transposition of one example, applied on the spectrogram and the labels.

    On a CQT, transposing by k semitones is a shift of 3k bins along the pitch
    axis. Bins shifted past the edges are zeroed (not wrapped around). The note
    vector is rotated by k and the bass moved by k, modulo 12.
    """
    k = tf.random.uniform([], min_shift, max_shift + 1, dtype=tf.int32)
    n_bins = k * BINS_PER_SEMITONE
    shifted = tf.roll(x, shift=n_bins, axis=0)
    source_bin = tf.range(CQT_N_BINS) - n_bins
    valid = tf.cast((source_bin >= 0) & (source_bin < CQT_N_BINS), x.dtype)
    shifted = shifted * valid[:, tf.newaxis, tf.newaxis]
    notes = tf.roll(notes, shift=k, axis=0)
    bass = tf.where(bass >= 0, tf.math.floormod(bass + k, 12), bass)
    return shifted, notes, bass


def make_dataset(features, notes, bass, batch_size: int = BATCH_SIZE,
                 training: bool = False, augment: bool = False,
                 seed: int = RANDOM_SEED) -> tf.data.Dataset:
    """tf.data pipeline yielding (spectrogram, targets, sample_weights) batches.

    Targets and weights are dicts keyed by the model's output names:
      "notes": 12 independent 0/1 targets (multi-label, sigmoid outputs);
      "bass" : one class in 0..11 (softmax output). Windows without any note
               have no bass, so their bass loss gets weight 0.
    """
    dataset = tf.data.Dataset.from_tensor_slices((features, notes, bass))
    if training:
        dataset = dataset.shuffle(len(features), seed=seed, reshuffle_each_iteration=True)

    def prepare(x, y_notes, y_bass):
        x = tf.cast(x, tf.float32)[..., tf.newaxis]          # (bins, frames, 1 channel)
        if augment:
            x, y_notes, y_bass = pitch_shift(x, y_notes, y_bass)
        targets = {"notes": y_notes, "bass": tf.maximum(y_bass, 0)}
        weights = {"notes": tf.constant(1.0), "bass": tf.cast(y_bass >= 0, tf.float32)}
        return x, targets, weights

    return (dataset.map(prepare, num_parallel_calls=tf.data.AUTOTUNE)
            .batch(batch_size)
            .prefetch(tf.data.AUTOTUNE))


# ---------------------------------------------------------------------------
# Command line: build the cache and run a sanity check
# ---------------------------------------------------------------------------

def main() -> None:
    build_cache()
    features, notes, _, _ = load_split("train")
    chroma = chroma_from_features(features)
    print(f"\nTrain features: {features.shape}  (windows, CQT bins, frames)")
    # Sanity check: the chroma energy should be clearly higher on annotated notes.
    print(f"Mean chroma on annotated notes:     {chroma[notes == 1].mean():.3f}")
    print(f"Mean chroma on non-annotated notes: {chroma[notes == 0].mean():.3f}")


if __name__ == "__main__":
    main()
