"""Corrected and extended experiments.

Three things Antal's repository does not do and that this module adds:

1. A *corrected* per-user evaluation: a properly fixed seed, the 100-tree forest
   the paper claims, and the full metric suite (not AUC alone).
2. The *real* Balabit task: score the official test sessions and grade them
   against public_labels.csv (the experiment the repo skips entirely).
3. An *open-world* test: impostors at test time are users the detector never
   saw during training, which is what a real account takeover looks like.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from config import (BALABIT_USERS, RANDOM_STATE, CATEGORICAL_FEATURES,
                    NUMERIC_FEATURES, FEATURE_COLUMNS)
from metrics import classification_metrics, equal_error_rate
from antal_protocol import keeporder_split


# =========================================================================== #
# Model factory
# =========================================================================== #
def make_model(name: str) -> Pipeline:
    """Return a preprocessing+estimator pipeline for the requested model.

    Tree ensembles are scale-invariant, so they only one-hot the two
    categorical features. Logistic Regression additionally standardises the
    numeric features (required for a well-conditioned linear model).
    """
    onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if name == "logreg":
        pre = ColumnTransformer([
            ("cat", onehot, CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ])
        clf = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
    else:
        pre = ColumnTransformer([
            ("cat", onehot, CATEGORICAL_FEATURES),
            ("num", "passthrough", NUMERIC_FEATURES),
        ])
        if name == "rf":
            clf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE,
                                         n_jobs=-1)
        elif name == "gb":
            # Histogram-based gradient boosting: same model family as the
            # assignment's "Gradient Boosting" but far faster on this many rows.
            clf = HistGradientBoostingClassifier(random_state=RANDOM_STATE)
        else:
            raise ValueError(f"Unknown model '{name}'")
    return Pipeline([("pre", pre), ("clf", clf)])


def balanced_user_frame(df, user_id, seed):
    """Positives = the user's actions; negatives = balanced sample of others."""
    pos = df[df["userid"] == user_id]
    neg = df[df["userid"] != user_id].sample(len(pos), random_state=seed)
    X = pd.concat([pos[FEATURE_COLUMNS], neg[FEATURE_COLUMNS]], ignore_index=True)
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    return X, y


# =========================================================================== #
# Experiment 1: corrected per-user evaluation with the full metric suite
# =========================================================================== #
def corrected_user_eval(df, user_id, model_name="rf", seed=RANDOM_STATE):
    """Train one detector for `user_id` and return the full metric suite.

    Threshold is set at the Equal Error Rate point (a defensible, prevalence-
    free operating point) rather than the arbitrary 0.5 Antal's accuracy uses.
    """
    X, y = balanced_user_frame(df, user_id, seed)
    Xtr, Xte, ytr, yte = keeporder_split(X.values, y, test_size=0.33)
    Xtr = pd.DataFrame(Xtr, columns=FEATURE_COLUMNS)
    Xte = pd.DataFrame(Xte, columns=FEATURE_COLUMNS)

    model = make_model(model_name).fit(Xtr, ytr)
    # Frame the impostor as the positive class (consistent with the real ATO
    # task): score = P(impostor) = column 0; label 1 = impostor. AUC is
    # invariant to this flip, so it stays directly comparable to Antal's AUC.
    impostor_scores = model.predict_proba(Xte)[:, 0]
    y_impostor = 1 - yte
    _, thr = equal_error_rate(y_impostor, impostor_scores)
    if not np.isfinite(thr):
        thr = 0.5
    out = classification_metrics(y_impostor, impostor_scores, threshold=thr)
    out["user"] = user_id
    out["model"] = model_name
    return out


def corrected_eval_all(df, model_name="rf", seed=RANDOM_STATE) -> pd.DataFrame:
    """Run corrected_user_eval for every Balabit user; return a tidy table."""
    rows = [corrected_user_eval(df, u, model_name, seed) for u in BALABIT_USERS]
    return pd.DataFrame(rows)


# =========================================================================== #
# Experiment 2: the real Balabit test-set task
# =========================================================================== #
def fit_user_detectors(train_feats, model_name="rf", seed=RANDOM_STATE):
    """Fit one detector per user from raw-extracted TRAINING actions."""
    detectors = {}
    for user_id in BALABIT_USERS:
        X, y = balanced_user_frame(train_feats, user_id, seed)
        detectors[user_id] = make_model(model_name).fit(X, y)
    return detectors


def score_test_sessions(detectors, test_feats):
    """Session-level anomaly score = mean impostor probability over its actions.

    `test_feats` must carry 'userid' (the claimed account) and 'session'.
    Each action is scored once by its claimed user's detector (one vectorised
    predict_proba per detector), then averaged per session.
    Returns a DataFrame: userid, session, score, n_actions.
    """
    scored = test_feats[["userid", "session"]].copy()
    scored["proba"] = np.nan
    for user_id, model in detectors.items():
        mask = (test_feats["userid"] == user_id).values
        # Column 0 == P(class 0) == P(impostor); higher => more likely illegal.
        scored.loc[mask, "proba"] = model.predict_proba(
            test_feats.loc[mask, FEATURE_COLUMNS])[:, 0]
    return (scored.groupby(["userid", "session"])
                  .agg(score=("proba", "mean"), n_actions=("proba", "size"))
                  .reset_index())


# =========================================================================== #
# Experiment 3: open-world (unseen-attacker) evaluation
# =========================================================================== #
def open_world_user_auc(df, user_id, seed=RANDOM_STATE):
    """AUC when test-time impostors are users unseen during training.

    The 9 non-target users are split into a 'known' impostor pool (training
    negatives) and a disjoint 'unknown' pool (test negatives). Compared with
    the closed-world AUC, the gap quantifies generalisation to new attackers.
    """
    rng = np.random.default_rng(seed)
    others = [u for u in BALABIT_USERS if u != user_id]
    rng.shuffle(others)
    known, unknown = others[:5], others[5:]

    pos = df[df["userid"] == user_id]
    pos_tr, pos_te = keeporder_one(pos)
    neg_known = df[df["userid"].isin(known)].sample(len(pos_tr), random_state=seed)
    neg_unknown = df[df["userid"].isin(unknown)].sample(len(pos_te), random_state=seed)

    Xtr = pd.concat([pos_tr[FEATURE_COLUMNS], neg_known[FEATURE_COLUMNS]])
    ytr = np.concatenate([np.ones(len(pos_tr)), np.zeros(len(neg_known))])
    Xte = pd.concat([pos_te[FEATURE_COLUMNS], neg_unknown[FEATURE_COLUMNS]])
    yte = np.concatenate([np.ones(len(pos_te)), np.zeros(len(neg_unknown))])

    model = make_model("rf").fit(Xtr, ytr)
    scores = model.predict_proba(Xte)[:, 1]
    return classification_metrics(yte, scores)["roc_auc"]


def keeporder_one(frame, test_size=0.33):
    """Chronological 2/3 train, 1/3 test split of a single user's actions."""
    n_test = int(len(frame) * test_size)
    return frame.iloc[:len(frame) - n_test], frame.iloc[len(frame) - n_test:]
