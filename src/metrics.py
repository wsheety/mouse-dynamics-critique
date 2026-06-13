"""Evaluation metric suite.

Antal reports a single number, ROC-AUC, on artificially balanced classes.
For an intrusion-detection task that is insufficient: AUC is threshold-free and
prevalence-independent, so it hides how a deployed detector behaves at a chosen
operating point and under the real (rare-attack) class balance. This module
computes the full suite the assignment asks for and adds prevalence-aware views.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.interpolate import interp1d
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, fbeta_score, matthews_corrcoef,
                             roc_auc_score, confusion_matrix, roc_curve,
                             average_precision_score)

from config import FBETA


def equal_error_rate(y_true, y_score):
    """Equal Error Rate: the point where FPR == FNR (1 - TPR).

    Standard biometric operating point; lower is better. Returns (eer, thr).
    """
    fpr, tpr, thr = roc_curve(y_true, y_score)
    try:
        eer = brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0)
        threshold = float(interp1d(fpr, thr)(eer))
    except (ValueError, ZeroDivisionError):
        eer, threshold = float("nan"), float("nan")
    return float(eer), threshold


def classification_metrics(y_true, y_score, threshold=0.5, beta=FBETA):
    """Full classification metric suite at a fixed decision threshold.

    Positive class = 1 = "impostor / illegal session" so that recall is the
    attack-detection rate and a false negative is a missed intrusion.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),         # = TPR
        "f1": f1_score(y_true, y_pred, zero_division=0),
        f"f{beta:g}": fbeta_score(y_true, y_pred, beta=beta, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred) if (tp + fp) and (tn + fn) else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
        "fnr": fn / (fn + tp) if (fn + tp) else 0.0,
    }
    # Ranking metrics need both classes present.
    if len(np.unique(y_true)) == 2:
        out["roc_auc"] = roc_auc_score(y_true, y_score)
        out["pr_auc"] = average_precision_score(y_true, y_score)
        out["eer"], _ = equal_error_rate(y_true, y_score)
    else:
        out["roc_auc"] = out["pr_auc"] = out["eer"] = float("nan")
    return out


def precision_at_prevalence(recall, fpr, prevalence):
    """Project precision to a realistic attack prevalence.

    AUC/recall/FPR are prevalence-independent, but precision is NOT. Given a
    detector's TPR (recall) and FPR measured on balanced data, this returns the
    precision that would be observed if attacks occurred with `prevalence`.

        precision = (TPR * p) / (TPR * p + FPR * (1 - p))

    This exposes the "base-rate fallacy": strong balanced-test AUC can still
    yield uselessly low precision when attacks are rare.
    """
    tpr_p = recall * prevalence
    fp_p = fpr * (1.0 - prevalence)
    return tpr_p / (tpr_p + fp_p) if (tpr_p + fp_p) > 0 else 0.0
