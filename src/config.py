"""Project-wide configuration: paths, constants, and the 39-feature schema.

This module centralises every "magic" value so that the notebook, the
reproduction scripts and the extended experiments all share one source of
truth (no duplicated constants across files).
"""
import os

# =========================================================================== #
# Paths
# =========================================================================== #
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
ANTAL_FEATURE_DIR = os.path.join(DATA_DIR, "antal_features")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
TABLE_DIR = os.path.join(RESULTS_DIR, "tables")
PUBLIC_LABELS = os.path.join(DATA_DIR, "public_labels.csv")


def resolve_raw_dir():
    """Locate the raw Balabit dataset (training_files/ + test_files/).

    Resolution order lets the same notebook run on a grader's machine
    (./data/raw) or in our sandbox without edits.
    """
    candidates = [
        os.environ.get("BALABIT_RAW"),
        os.path.join(DATA_DIR, "raw", "Mouse-Dynamics-Challenge"),
        os.path.join(DATA_DIR, "raw"),
        "/tmp/clones/Mouse-Dynamics-Challenge",
    ]
    for path in candidates:
        if path and os.path.isdir(os.path.join(path, "training_files")):
            return path
    # Fall back to the documented default even if missing, so error messages
    # point the user to the right place.
    return os.path.join(DATA_DIR, "raw", "Mouse-Dynamics-Challenge")


RAW_DIR = resolve_raw_dir()

# =========================================================================== #
# Dataset constants
# =========================================================================== #
# The 10 Balabit user accounts (folder names drop the "user" prefix).
BALABIT_USERS = [7, 9, 12, 15, 16, 20, 21, 23, 29, 35]

# Action-type encoding used by Antal's feature files.
ACTION_TYPE_CODE = {"MM": 1, "PC": 3, "DD": 4}
ACTION_TYPE_NAME = {1: "MM", 3: "PC", 4: "DD"}

# A single, properly-fixed seed (Antal's RANDOM_STATE = np.random.seed(0)
# evaluates to None, which silently disables determinism - see the report).
RANDOM_STATE = 42

# Beta for the F-beta score. beta=2 weights recall higher than precision,
# which matches an intrusion-detection setting where missing an attack
# (false negative) is costlier than a false alarm.
FBETA = 2.0

# =========================================================================== #
# 39-feature schema (column order matches Antal's CSV header exactly)
# =========================================================================== #
FEATURE_COLUMNS = [
    "type_of_action", "traveled_distance_pixel", "elapsed_time",
    "direction_of_movement", "straightness", "num_points", "sum_of_angles",
    "mean_curv", "sd_curv", "max_curv", "min_curv",
    "mean_omega", "sd_omega", "max_omega", "min_omega",
    "largest_deviation", "dist_end_to_end_line", "num_critical_points",
    "mean_vx", "sd_vx", "max_vx", "min_vx",
    "mean_vy", "sd_vy", "max_vy", "min_vy",
    "mean_v", "sd_v", "max_v", "min_v",
    "mean_a", "sd_a", "max_a", "min_a",
    "mean_jerk", "sd_jerk", "max_jerk", "min_jerk",
    "a_beg_time",
]
LABEL_COLUMN = "userid"

# Categorical features (encoded as integers in the raw CSV).
CATEGORICAL_FEATURES = ["type_of_action", "direction_of_movement"]
NUMERIC_FEATURES = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_FEATURES]


def ensure_dirs():
    """Create the results output directories if they do not yet exist."""
    for d in (RESULTS_DIR, FIG_DIR, TABLE_DIR):
        os.makedirs(d, exist_ok=True)
