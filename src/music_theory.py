"""Explicit musical facts: pitch classes, chord intervals, and theoretical explanations.

These definitions encode musical knowledge; they do not transcribe notes from audio.
"""

NATURAL_NOTES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
CHORD_INTERVALS = {
    "maj": [0, 4, 7],
    "min": [0, 3, 7],
    "7": [0, 4, 7, 10],
    "maj7": [0, 4, 7, 11],
    "min7": [0, 3, 7, 10],
    "maj6": [0, 4, 7, 9],
    "min6": [0, 3, 7, 9],
    "dim": [0, 3, 6],
    "hdim7": [0, 3, 6, 10],
    "sus2": [0, 2, 7],
    "sus4": [0, 5, 7],
    "5": [0, 7],
}


def explain_chord(label):
    root, quality = label.split(":", 1)
    intervals = list(CHORD_INTERVALS[quality])
    root_index = NOTE_NAMES.index(root)
    return {
        "chord": label,
        "intervals_semitones": intervals,
        "notes": [NOTE_NAMES[(root_index + value) % 12] for value in intervals],
    }
