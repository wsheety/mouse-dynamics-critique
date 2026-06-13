"""Loading helpers for the Balabit dataset and Antal's precomputed features."""
import os
import glob
import pandas as pd

from config import (ANTAL_FEATURE_DIR, RAW_DIR, PUBLIC_LABELS,
                    FEATURE_COLUMNS, LABEL_COLUMN)


def load_antal_features(num_training_actions: int = 1000) -> pd.DataFrame:
    """Load Antal's precomputed 39-feature Balabit file (FIRST-N actions/user).

    num_training_actions must be one of {50, 100, 250, 500, 1000}; these are
    the chronologically first N mouse actions extracted per user.
    """
    path = os.path.join(
        ANTAL_FEATURE_DIR, f"balabit_39feat_PC_MM_DD_{num_training_actions}.csv")
    frame = pd.read_csv(path)
    # Guard against silent schema drift between our config and the CSV.
    expected = FEATURE_COLUMNS + [LABEL_COLUMN]
    assert list(frame.columns) == expected, "Feature schema mismatch with config"
    return frame


def load_public_labels() -> pd.DataFrame:
    """Return the official test-session labels (filename, is_illegal)."""
    return pd.read_csv(PUBLIC_LABELS)


def session_path(split: str, user_id: int, filename: str) -> str:
    """Build the path to a single raw session file."""
    return os.path.join(RAW_DIR, f"{split}_files", f"user{user_id}", filename)


def list_session_files(split: str, user_id: int):
    """List raw session filenames for a user in 'training' or 'test'."""
    folder = os.path.join(RAW_DIR, f"{split}_files", f"user{user_id}")
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(folder, "*")))


def load_raw_session(path: str) -> pd.DataFrame:
    """Load a raw session log: record/client timestamps, button, state, x, y."""
    frame = pd.read_csv(path)
    frame.columns = [c.strip() for c in frame.columns]
    return frame


def raw_available() -> bool:
    """True if the raw Balabit dataset is present (needed for extraction)."""
    return os.path.isdir(os.path.join(RAW_DIR, "training_files"))


def load_extracted(split: str) -> pd.DataFrame:
    """Load our re-extracted action features for 'training' or 'test'.

    Prefers the committed gzipped cache so the notebook runs without the raw
    242 MB dataset; falls back to a plain CSV if present.
    """
    from config import DATA_DIR
    base = os.path.join(DATA_DIR, "extracted", f"{split}_features")
    for ext in (".csv.gz", ".csv"):
        if os.path.exists(base + ext):
            return pd.read_csv(base + ext)
    raise FileNotFoundError(
        f"No extracted cache for '{split}'. Run scripts/extract_features.py first.")
