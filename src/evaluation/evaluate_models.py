"""Reusable evaluation helpers: metrics, reports, confusion matrices, plots."""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

CLASS_ORDER = ["0-35", "36-52", "53-69", "ge70"]


def slugify(name: str) -> str:
    return name.lower().replace(" ", "_")


def get_class_labels(*label_arrays):
    """Class labels in the natural VA order (only those that are present)."""
    present = set()
    for array in label_arrays:
        present |= set(pd.Series(array).unique())
    ordered = [c for c in CLASS_ORDER if c in present]
    extras = sorted(present - set(ordered))
    return ordered + extras


def compute_metrics(y_true, y_pred) -> dict:
    """Accuracy plus macro and weighted precision / recall / F1."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Macro Precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Macro Recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "Macro F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Weighted F1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def save_classification_report(y_true, y_pred, path, labels=None) -> pd.DataFrame:
    labels = labels or get_class_labels(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, labels=labels, zero_division=0, output_dict=True
    )
    frame = pd.DataFrame(report).transpose()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    frame.to_csv(path)
    return frame


def plot_confusion_matrix(
    y_true, y_pred, title, path=None, labels=None, normalize=False, show=False
):
    """Plot (and optionally save) a confusion matrix.

    normalize=True shows row percentages (recall per class), which is easier
    to read when the classes are imbalanced.
    """
    labels = labels or get_class_labels(y_true, y_pred)
    matrix = confusion_matrix(y_true, y_pred, labels=labels)

    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(matrix, row_sums, out=np.zeros_like(matrix, dtype=float), where=row_sums != 0)
        fmt = ".2f"
    else:
        fmt = "d"

    plt.figure(figsize=(7, 5.5))
    sns.heatmap(
        matrix, annot=True, fmt=fmt, cmap="Blues",
        xticklabels=labels, yticklabels=labels,
    )
    plt.title(title + (" (normalized)" if normalize else ""))
    plt.xlabel("Predicted class")
    plt.ylabel("Actual class")
    plt.tight_layout()

    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        plt.savefig(path, dpi=300)
    if show:
        plt.show()
    plt.close()


def evaluate_model(model, X, y, name, split_name="validation", results_dir="results"):
    """Predict, compute metrics and save the report + confusion matrices."""
    predictions = model.predict(X)
    labels = get_class_labels(y, predictions)
    slug = slugify(name)

    metrics = compute_metrics(y, predictions)

    save_classification_report(
        y, predictions,
        os.path.join(results_dir, "metrics", f"{slug}_{split_name}_classification_report.csv"),
        labels,
    )
    for normalize in (False, True):
        suffix = "_normalized" if normalize else ""
        plot_confusion_matrix(
            y, predictions, f"{name} - {split_name.title()}",
            os.path.join(results_dir, "confusion_matrices", f"{slug}_{split_name}_confusion_matrix{suffix}.png"),
            labels, normalize,
        )
    return metrics, predictions


def plot_model_comparison(comparison: pd.DataFrame, path=None, show=False):
    """Grouped bar chart of the key metrics for all models."""
    metrics = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]
    frame = comparison.set_index("Model")[metrics]

    ax = frame.plot(kind="bar", figsize=(11, 6), width=0.8)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.set_title("Model comparison on the validation set")
    ax.legend(loc="lower right")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        plt.savefig(path, dpi=300)
    if show:
        plt.show()
    plt.close()


def plot_feature_importance(model, feature_names, path=None, top_n=15, title=None, show=False):
    """Plot feature importance for tree models or coefficient size for linear ones.

    Returns a DataFrame, or None if the model does not expose importances.
    """
    estimator = model.steps[-1][1] if hasattr(model, "steps") else model

    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        values = np.abs(estimator.coef_).mean(axis=0)
    else:
        return None

    frame = (
        pd.DataFrame({"Feature": list(feature_names), "Importance": values})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    top = frame.head(top_n).iloc[::-1]
    plt.figure(figsize=(8, 6))
    plt.barh(top["Feature"], top["Importance"])
    plt.xlabel("Importance")
    plt.title(title or "Feature importance")
    plt.tight_layout()

    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        plt.savefig(path, dpi=300)
        frame.to_csv(os.path.splitext(path)[0] + ".csv", index=False)
    if show:
        plt.show()
    plt.close()
    return frame
