"""Shared paths and experiment settings for the whole project.

Values marked "candidate" are starting points that the experiments
in the notebook will validate or change.
"""

from pathlib import Path

# --- Paths (resolved from this file, so they work from any working directory) ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
GUITARSET_DIR = DATA_DIR / "guitarset"     # raw dataset downloaded by mirdata
CACHE_DIR = DATA_DIR / "cache"             # precomputed features and label tables
MODELS_DIR = PROJECT_ROOT / "models"       # trained weights + preprocessing settings
RUNS_DIR = PROJECT_ROOT / "runs"           # training histories and metrics per experiment
SYMBOLIC_DIR = Path(__file__).resolve().parent / "symbolic"  # Prolog knowledge base

# --- Reproducibility ---
RANDOM_SEED = 42

# --- Dataset ---
# GuitarSet parts to download: annotations + two mono audio versions (~1 GB).
# The 6-channel "hex" recordings are skipped: the annotations already give per-string notes.
GUITARSET_PARTS = ("annotations", "audio_mic", "audio_mix")

# --- Audio ---
SAMPLE_RATE = 22050        # Hz; enough for guitar fundamentals and their first harmonics
HOP_LENGTH = 512           # samples between frames, about 23 ms at 22.05 kHz

# --- Constant-Q transform (log-frequency spectrogram) ---
CQT_FMIN_NOTE = "C2"       # just below the low E string (E2), allows drop tunings
CQT_BINS_PER_OCTAVE = 36   # 3 bins per semitone: tolerant to slight detuning
CQT_N_OCTAVES = 6          # C2 to C8
CQT_N_BINS = CQT_BINS_PER_OCTAVE * CQT_N_OCTAVES

# --- Windows cut from chord segments (candidate values) ---
WINDOW_SECONDS = 1.0       # length of the audio window given to the model
WINDOW_HOP_SECONDS = 0.5   # step between consecutive windows inside one chord segment
NOTE_MIN_OVERLAP = 0.25    # a note counts as "sounding" if it covers >= 25 % of the window

# --- Split by guitarist (GuitarSet player IDs are "00" to "05") ---
VAL_PLAYERS = ("04",)
TEST_PLAYERS = ("05",)

# --- Labels ---
PITCH_CLASSES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

# --- Augmentation ---
# Pitch shift applied on the CQT (3 bins = 1 semitone), labels transposed with it.
# -4..+7 gives all 12 transpositions while keeping the low E string (E2,
# 4 semitones above the CQT's lowest note C2) inside the spectrogram.
PITCH_SHIFT_MIN = -4
PITCH_SHIFT_MAX = 7

# --- Training input ---
BATCH_SIZE = 64            # candidate
