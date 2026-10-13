"""Shared paths and experiment settings for the whole project.

Values marked "candidate" are starting points that the experiments
in the notebook will validate or change.
"""

from pathlib import Path

# --- Paths (resolved from this file, so they work from any working directory) ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
GUITARSET_DIR = DATA_DIR / "guitarset"     # raw dataset downloaded by mirdata
CACHE_DIR = DATA_DIR / "cache"             # precomputed features (CQT, labels)
MODELS_DIR = PROJECT_ROOT / "models"       # trained weights + preprocessing settings
RUNS_DIR = PROJECT_ROOT / "runs"           # training histories and metrics per experiment
SYMBOLIC_DIR = Path(__file__).resolve().parent / "symbolic"  # Prolog knowledge base

# --- Reproducibility ---
RANDOM_SEED = 42

# --- Audio ---
SAMPLE_RATE = 22050        # Hz; enough for guitar fundamentals and their first harmonics
HOP_LENGTH = 512           # samples between frames, about 23 ms at 22.05 kHz

# --- Constant-Q transform (log-frequency spectrogram) ---
CQT_FMIN_NOTE = "C2"       # just below the low E string (E2), allows drop tunings
CQT_BINS_PER_OCTAVE = 36   # 3 bins per semitone: tolerant to slight detuning
CQT_N_OCTAVES = 6          # C2 to C8
CQT_N_BINS = CQT_BINS_PER_OCTAVE * CQT_N_OCTAVES

# --- Segmentation (candidate values) ---
WINDOW_SECONDS = 1.0       # length of the audio window given to the model
MIN_SEGMENT_SECONDS = 0.5  # chord segments shorter than this are discarded

# --- Split by guitarist (GuitarSet player IDs are "00" to "05") ---
VAL_PLAYERS = ("04",)
TEST_PLAYERS = ("05",)

# --- Labels ---
PITCH_CLASSES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
