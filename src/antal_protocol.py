"""Faithful reproduction of Antal's per-user evaluation protocol.

Mirrors measurements/evaluate_classifier.py from
github.com/margitantal68/mouse_dynamics_balabit_chaoshen_dfl:

  * one binary Random Forest per user,
  * positives  = that user's actions,
  * negatives  = a balanced random sample of OTHER users' actions,
  * chronological ("keep order") 2/3 train / 1/3 test split,
  * Scenario 1: score a single action; Scenario 2: average the impostor
    probability over a sliding window of consecutive actions (90% overlap).

We expose two knobs the original hard-codes so the report can quantify their
impact: `n_estimators` (README claims 100; the code uses the sklearn default)
and `random_state` (the original sets RANDOM_STATE = np.random.seed(0), which
is None -> determinism is silently disabled).
"""
import copy
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, auc

from config import BALABIT_USERS


def keeporder_split(X, y, test_size=0.33):
    """Replicate Antal's chronological split exactly.

    Assumes rows are ordered [all positives; all negatives] with equal counts.
    The first (1 - test_size) of each half is training; the remainder is test.
    """
    n_pos = len(X) // 2
    n_pos_test = int(n_pos * test_size)
    n_pos_train = n_pos - n_pos_test
    X_train = np.concatenate((X[0:n_pos_train], X[n_pos:n_pos + n_pos_train]))
    y_train = np.concatenate((y[0:n_pos_train], y[n_pos:n_pos + n_pos_train]))
    X_test = np.concatenate((X[n_pos_train:n_pos], X[n_pos + n_pos_train:]))
    y_test = np.concatenate((y[n_pos_train:n_pos], y[n_pos + n_pos_train:]))
    return X_train, X_test, y_train, y_test


def _select_negatives(df, user_id, n_samples, rng_seed):
    """Balanced random sample of other users' actions (the impostor pool)."""
    other = df[df["userid"] != user_id]
    return other.sample(n_samples, random_state=rng_seed)


def _sliding_window_scores(proba_pos, proba_neg, num_actions):
    """Average the impostor probability over `num_actions` consecutive actions.

    Positives and negatives are windowed separately so a window never straddles
    the class boundary (matching the original implementation).
    """
    def windowed(scores):
        scores = np.asarray(scores)
        if num_actions == 1 or len(scores) < num_actions:
            return scores
        kernel = np.ones(num_actions) / num_actions
        return np.convolve(scores, kernel, mode="valid")

    pos = windowed(proba_pos)
    neg = windowed(proba_neg)
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    s = np.concatenate([pos, neg])
    return y, s


def evaluate_user(df, user_id, num_actions=1, n_estimators=10,
                  random_state=None, test_size=0.33):
    """Return ROC-AUC for one user under Antal's protocol."""
    pos = df[df["userid"] == user_id].copy()
    n = len(pos)
    pos_arr = copy.deepcopy(pos.values)
    pos_arr[:, -1] = 1

    neg = _select_negatives(df, user_id, n, random_state)
    neg_arr = copy.deepcopy(neg.values)
    neg_arr[:, -1] = 0

    data = np.concatenate([pos_arr, neg_arr])
    X, y = data[:, :-1].astype(float), data[:, -1].astype(int)
    X_train, X_test, y_train, y_test = keeporder_split(X, y, test_size)

    model = RandomForestClassifier(n_estimators=n_estimators,
                                   random_state=random_state, n_jobs=-1)
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]

    proba_pos = proba[y_test == 1]
    proba_neg = proba[y_test == 0]
    y_eval, s_eval = _sliding_window_scores(proba_pos, proba_neg, num_actions)
    fpr, tpr, _ = roc_curve(y_eval, s_eval)
    return auc(fpr, tpr)


def evaluate_all_users(df, num_actions=1, n_estimators=10, random_state=None):
    """Per-user AUC dict + mean over the 10 Balabit users."""
    aucs = {u: evaluate_user(df, u, num_actions, n_estimators, random_state)
            for u in BALABIT_USERS}
    aucs_series = pd.Series(aucs, name="auc")
    return aucs_series, float(aucs_series.mean())
