"""Paths and constants. Everything is relative to the repository, or set by
environment variables, so the code runs on any machine."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# The EEG dataset ships inside this repository, one folder per condition.
DATASET_ROOT = Path(os.getenv("NEURORAG_DATASET", REPO_ROOT))
DB_PATH = Path(os.getenv("NEURORAG_DB", REPO_ROOT / "neurorag.sqlite"))
RESULTS_DIR = REPO_ROOT / "results"

CONDITIONS = {
    "CMPS": "Complex Mathematical Problem solving (CMPS)",
    "HORROR": "Horrer Video Stimulation",
    "MUSIC": "Participants Listening to Relaxing Music",
    "SCWT": "Stroop Colour Word Test(SCWT)",
    "TMCT": "Trier Mental Challenge Test (TMCT)",
}

# Emotiv Insight montage, 128 Hz
EEG_CHANNELS = ["AF3", "T7", "Pz", "T8", "AF4"]
SFREQ = 128

BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 45),
}

# Epoching and artefact rejection
EPOCH_SECONDS = 4
MIN_EEG_QUALITY = 50       # Emotiv EQ_OVERALL (0-100) required for an epoch
MAX_PTP_UV = 500.0         # reject epochs with any channel above this peak-to-peak
MIN_GOOD_EPOCHS = 5

# LLM (OpenRouter)
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
LLM_MODEL = os.getenv("NEURORAG_LLM_MODEL", "openai/gpt-oss-120b")
