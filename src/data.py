"""GuitarSet loading, chord windows and labels.

This module turns GuitarSet into one table where each row is a short audio
window cut from inside a chord segment of a "comp" (accompaniment) take, with:

- metadata: track, guitarist, split, style, tempo, window start/end;
- the chord as written on the lead sheet and as actually performed;
- the notes really sounding in the window (from the per-string note
  annotations): a 12-value pitch-class vector and the bass note.

Run from the repository root to download the data and build the table:

    python -m src.data
"""

from __future__ import annotations

from pathlib import Path

import librosa
import mir_eval
import mirdata
import numpy as np
import pandas as pd

from src.config import (
    CACHE_DIR,
    GUITARSET_DIR,
    GUITARSET_PARTS,
    NOTE_MIN_OVERLAP,
    PITCH_CLASSES,
    SAMPLE_RATE,
    TEST_PLAYERS,
    VAL_PLAYERS,
    WINDOW_HOP_SECONDS,
    WINDOW_SECONDS,
)

# Table of windows produced by build_window_index() and saved by main().
WINDOWS_CSV = CACHE_DIR / "windows.csv"

# One column per pitch class (pc_C ... pc_B): 1 if that note sounds in the window.
PC_COLUMNS = [f"pc_{name}" for name in PITCH_CLASSES]

# Audio versions available after download: microphone and pickup mix.
AUDIO_SOURCES = ("mic", "mix")


# ---------------------------------------------------------------------------
# Dataset access and download
# ---------------------------------------------------------------------------

def load_guitarset():
    """Return the mirdata GuitarSet loader pointing at data/guitarset/."""
    return mirdata.initialize("guitarset", data_home=str(GUITARSET_DIR))


def missing_parts(dataset) -> list[str]:
    """List the selected GuitarSet parts whose folder is not on disk yet."""
    return [
        part for part in GUITARSET_PARTS
        if not (GUITARSET_DIR / dataset.remotes[part].destination_dir).is_dir()
    ]


def download_guitarset(dataset=None) -> None:
    """Download only the parts listed in GUITARSET_PARTS, skipping those present.

    mirdata re-downloads parts when zip cleanup is enabled, so we check the
    extracted folders ourselves before calling it.
    """
    dataset = dataset or load_guitarset()
    todo = missing_parts(dataset)
    if not todo:
        print("GuitarSet: all selected parts already downloaded.")
        return
    print(f"GuitarSet: downloading {todo} into {GUITARSET_DIR} ...")
    # cleanup=True deletes each zip after extraction to save disk space.
    dataset.download(partial_download=list(todo), cleanup=True)


def comp_tracks(dataset) -> dict:
    """Return the comp (accompaniment) tracks only: the solo takes are melodies."""
    return {tid: t for tid, t in dataset.load_tracks().items() if t.mode == "comp"}


def split_for_player(player_id: str) -> str:
    """Assign a whole guitarist to one split, so test players are never heard in training."""
    if player_id in TEST_PLAYERS:
        return "test"
    if player_id in VAL_PLAYERS:
        return "val"
    return "train"


def audio_path(track, source: str = "mix") -> str:
    """Path of a track's mono audio: 'mix' (pickup) or 'mic' (microphone)."""
    if source not in AUDIO_SOURCES:
        raise ValueError(f"source must be one of {AUDIO_SOURCES}, got {source!r}")
    return track.audio_mix_path if source == "mix" else track.audio_mic_path


def load_track_audio(track, source: str = "mix", sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load a whole track as mono float audio, resampled to the project sample rate."""
    audio, _ = librosa.load(audio_path(track, source), sr=sr, mono=True)
    return audio


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

def parse_chord(label: str) -> dict:
    """Split a chord label such as 'A:min7/b3' into root, quality and bass.

    Returns root_pc = -1 for 'N' (no chord) or 'X' (unknown).
    """
    if label in ("N", "X"):
        return {"root_pc": -1, "quality": label, "bass": ""}
    root, quality, _extensions, bass = mir_eval.chord.split(label)
    return {
        "root_pc": int(mir_eval.chord.pitch_class_to_semitone(root)),
        "quality": quality,
        "bass": "" if bass == "1" else bass,  # bass interval, e.g. 'b3'; '' = root position
    }


def label_at(chord_data, time: float) -> str:
    """Chord label of an annotation at a given time ('N' if none covers it)."""
    inside = (chord_data.intervals[:, 0] <= time) & (time < chord_data.intervals[:, 1])
    hits = np.flatnonzero(inside)
    return chord_data.labels[hits[0]] if len(hits) else "N"


def sounding_notes(notes, start: float, end: float,
                   min_overlap: float = NOTE_MIN_OVERLAP) -> np.ndarray:
    """MIDI numbers of the notes covering at least `min_overlap` of [start, end).

    `notes` is a mirdata NoteData (all six strings merged). Pitches are rounded
    because GuitarSet stores slightly detuned, fractional MIDI values.
    """
    if notes is None or len(notes.pitches) == 0:
        return np.empty(0, dtype=int)
    onsets, offsets = notes.intervals[:, 0], notes.intervals[:, 1]
    overlap = np.minimum(offsets, end) - np.maximum(onsets, start)
    keep = overlap >= min_overlap * (end - start)
    return np.round(notes.pitches[keep]).astype(int)


def note_labels(midi_notes: np.ndarray) -> dict:
    """12-value pitch-class vector + bass note from a set of MIDI notes."""
    pitch_classes = np.zeros(12, dtype=int)
    pitch_classes[midi_notes % 12] = 1
    if len(midi_notes):
        bass_midi = int(midi_notes.min())
        bass_pc = bass_midi % 12
    else:  # silence or only muted strokes in this window
        bass_midi, bass_pc = -1, -1
    labels = dict(zip(PC_COLUMNS, pitch_classes.tolist()))
    labels.update(n_notes=int(len(np.unique(midi_notes))), bass_midi=bass_midi, bass_pc=bass_pc)
    return labels


# ---------------------------------------------------------------------------
# Window table
# ---------------------------------------------------------------------------

def windows_in_segment(start: float, end: float,
                       window: float = WINDOW_SECONDS,
                       hop: float = WINDOW_HOP_SECONDS) -> list[tuple[float, float]]:
    """Fixed-length windows lying entirely inside one chord segment.

    Segments shorter than `window` give no window (they are counted as dropped).
    """
    out, t = [], start
    while t + window <= end + 1e-6:
        out.append((t, t + window))
        t += hop
    return out


def track_windows(track, window: float = WINDOW_SECONDS, hop: float = WINDOW_HOP_SECONDS,
                  min_overlap: float = NOTE_MIN_OVERLAP) -> tuple[list[dict], int, int]:
    """All windows of one comp track, plus segment counts (total, dropped as too short)."""
    leadsheet = track.leadsheet_chords   # chords as instructed to the player
    performed = track.inferred_chords    # chords as played, inferred from the notes
    notes = track.notes_all              # every note on every string

    rows, n_segments, n_dropped = [], 0, 0
    for (seg_start, seg_end), ls_label in zip(leadsheet.intervals, leadsheet.labels):
        if ls_label in ("N", "X"):
            continue
        n_segments += 1
        windows = windows_in_segment(seg_start, seg_end, window, hop)
        if not windows:
            n_dropped += 1
            continue

        ls = parse_chord(ls_label)
        for w_start, w_end in windows:
            perf_label = label_at(performed, (w_start + w_end) / 2)
            perf = parse_chord(perf_label)
            row = {
                "track_id": track.track_id,
                "player_id": track.player_id,
                "split": split_for_player(track.player_id),
                "style": track.style,
                "tempo": track.tempo,
                "start": round(float(w_start), 4),
                "end": round(float(w_end), 4),
                "leadsheet_label": ls_label,
                "leadsheet_root_pc": ls["root_pc"],
                "leadsheet_quality": ls["quality"],
                "performed_label": perf_label,
                "performed_root_pc": perf["root_pc"],
                "performed_quality": perf["quality"],
                "performed_bass": perf["bass"],
            }
            row.update(note_labels(sounding_notes(notes, w_start, w_end, min_overlap)))
            rows.append(row)
    return rows, n_segments, n_dropped


def build_window_index(dataset=None, window: float = WINDOW_SECONDS,
                       hop: float = WINDOW_HOP_SECONDS,
                       min_overlap: float = NOTE_MIN_OVERLAP) -> tuple[pd.DataFrame, dict]:
    """Build the window table for every comp track and return it with summary counts."""
    dataset = dataset or load_guitarset()
    tracks = comp_tracks(dataset)

    rows, n_segments, n_dropped = [], 0, 0
    for track in tracks.values():
        track_rows, segs, dropped = track_windows(track, window, hop, min_overlap)
        rows.extend(track_rows)
        n_segments += segs
        n_dropped += dropped

    table = pd.DataFrame(rows)
    stats = {
        "tracks": len(tracks),
        "chord_segments": n_segments,
        "segments_too_short": n_dropped,
        "windows": len(table),
    }
    return table, stats


def load_window_index(path: Path = WINDOWS_CSV) -> pd.DataFrame:
    """Read the saved window table (track and player IDs kept as strings)."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: run 'python -m src.data' first.")
    return pd.read_csv(path, dtype={"track_id": str, "player_id": str})


def check_files(dataset) -> list[str]:
    """List comp tracks with a missing annotation or audio file."""
    problems = []
    for tid, track in comp_tracks(dataset).items():
        for path in (track.jams_path, track.audio_mix_path, track.audio_mic_path):
            if not Path(path).is_file():
                problems.append(f"{tid}: missing {path}")
    return problems


def main() -> None:
    dataset = load_guitarset()
    download_guitarset(dataset)

    problems = check_files(dataset)
    if problems:
        print(f"{len(problems)} missing files, for example:")
        print("\n".join(problems[:5]))
        raise SystemExit(1)

    table, stats = build_window_index(dataset)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(WINDOWS_CSV, index=False)

    print(f"Saved {WINDOWS_CSV}")
    print(stats)
    print("\nWindows per split:")
    print(table["split"].value_counts().to_string())
    print("\nLead-sheet chord qualities:")
    print(table["leadsheet_quality"].value_counts().to_string())
    print("\nWindows with no sounding note:", int((table["n_notes"] == 0).sum()))


if __name__ == "__main__":
    main()
