"""Reusable plotting helpers (kept thin so notebook cells stay short)."""
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix

from config import FIG_DIR

sns.set_theme(style="whitegrid", context="notebook")


def save_figure(fig, name):
    """Save a figure to results/figures and return its path."""
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def feature_histograms(frame, columns, name, ncols=4):
    """Grid of histograms for the given numeric columns."""
    nrows = int(np.ceil(len(columns) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
    for ax, col in zip(axes.ravel(), columns):
        sns.histplot(frame[col], bins=40, ax=ax, color="#4C72B0")
        ax.set_title(col, fontsize=9)
        ax.set_xlabel("")
    for ax in axes.ravel()[len(columns):]:
        ax.set_visible(False)
    fig.tight_layout()
    return save_figure(fig, name)


def correlation_heatmap(corr, title, name):
    """Heatmap for a precomputed correlation matrix."""
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0, square=True,
                cbar_kws={"shrink": 0.6}, ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    return save_figure(fig, name)


def roc_panel(score_sets, name, title="ROC curves"):
    """Overlay ROC curves. `score_sets` = {label: (y_true, y_score)}."""
    fig, ax = plt.subplots(figsize=(6, 6))
    for label, (y_true, y_score) in score_sets.items():
        fpr, tpr, _ = roc_curve(y_true, y_score)
        ax.plot(fpr, tpr, label=f"{label} (AUC={auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return save_figure(fig, name)


def confusion_panel(y_true, y_pred, name, title="Confusion matrix"):
    """Annotated confusion matrix (rows = true, cols = predicted)."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["legal", "illegal"],
                yticklabels=["legal", "illegal"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    return save_figure(fig, name)


def importance_bar(importances, feature_names, name, top=15):
    """Horizontal bar chart of the top-N feature importances."""
    order = np.argsort(importances)[::-1][:top]
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(x=np.asarray(importances)[order],
                y=np.asarray(feature_names)[order], color="#55A868", ax=ax)
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {top} feature importances")
    fig.tight_layout()
    return save_figure(fig, name)


def bar_compare(series, name, ylabel, title, rotate=0):
    """Simple labelled bar chart from a pandas Series."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    series.plot(kind="bar", color="#C44E52", ax=ax)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=rotate)
    fig.tight_layout()
    return save_figure(fig, name)
