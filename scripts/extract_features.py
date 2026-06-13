#!/usr/bin/env python3
"""Re-extract the 39-feature action tables from the raw Balabit dataset.

Produces data/extracted/training_features.csv.gz (all 65 training sessions,
labelled by account) and data/extracted/test_features.csv.gz (every action of
the 816 officially labelled test sessions, tagged with the claimed account and
the session name). Run scripts/download_data.sh first, or point BALABIT_RAW
at an existing clone of the raw dataset.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import config                                        # noqa: E402
import data_io                                       # noqa: E402
from features import extract_session_features        # noqa: E402


def extract_split(split: str, keep_sessions=None) -> pd.DataFrame:
    """Extract features for every session of a split ('training' or 'test')."""
    frames = []
    for user_id in config.BALABIT_USERS:
        for session in data_io.list_session_files(split, user_id):
            if keep_sessions is not None and session not in keep_sessions:
                continue
            raw = data_io.load_raw_session(data_io.session_path(split, user_id, session))
            feats = extract_session_features(raw)
            feats["userid"] = user_id
            feats["session"] = session
            frames.append(feats)
        print(f"[{split}] user{user_id}: done", flush=True)
    return pd.concat(frames, ignore_index=True)


def main():
    if not data_io.raw_available():
        sys.exit("Raw dataset not found. Run scripts/download_data.sh "
                 "or set BALABIT_RAW.")
    out_dir = os.path.join(config.DATA_DIR, "extracted")
    os.makedirs(out_dir, exist_ok=True)

    train = extract_split("training")
    train.to_csv(os.path.join(out_dir, "training_features.csv.gz"), index=False)
    print("training:", train.shape)

    labelled = set(data_io.load_public_labels()["filename"])
    test = extract_split("test", keep_sessions=labelled)
    test.to_csv(os.path.join(out_dir, "test_features.csv.gz"), index=False)
    print("test:", test.shape)


if __name__ == "__main__":
    main()
