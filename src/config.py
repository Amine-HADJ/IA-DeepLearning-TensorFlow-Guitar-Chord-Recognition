"""Shared paths and initial experiment settings."""

from pathlib import Path

# Resolve paths independently of the working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

# Initial settings to validate against the selected dataset.
RANDOM_SEED = 42
SAMPLE_RATE = 22050
CLIP_DURATION_SECONDS = 2.0
