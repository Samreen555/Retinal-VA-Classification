"""Checks for the processed datasets (run before training)."""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "grouped_VA"
EXPECTED_CLASSES = {"0-35", "36-52", "53-69", "ge70"}


def validate_split(frame: pd.DataFrame, name: str, reference_columns=None) -> list:
    """Return a list of problems found in one processed dataset (empty = OK)."""
    problems = []

    if TARGET not in frame.columns:
        return [f"{name}: target column '{TARGET}' is missing"]

    features = frame.drop(columns=[TARGET])

    if features.isnull().any().any():
        problems.append(f"{name}: contains missing values")
    if np.isinf(features.select_dtypes(include="number")).any().any():
        problems.append(f"{name}: contains infinite values")
    non_numeric = list(features.select_dtypes(exclude="number").columns)
    if non_numeric:
        problems.append(f"{name}: non-numeric columns {non_numeric}")
    if frame[TARGET].isnull().any():
        problems.append(f"{name}: target has missing values")

    unexpected = set(frame[TARGET].unique()) - EXPECTED_CLASSES
    if unexpected:
        problems.append(f"{name}: unexpected classes {sorted(unexpected)}")

    if reference_columns is not None and list(frame.columns) != list(reference_columns):
        problems.append(f"{name}: columns differ from the training set")

    return problems


def validate_all(train: pd.DataFrame, validation: pd.DataFrame, test: pd.DataFrame) -> bool:
    """Validate the three splits, print a summary and return True if all pass."""
    all_problems = []
    all_problems += validate_split(train, "train")
    all_problems += validate_split(validation, "validation", train.columns)
    all_problems += validate_split(test, "test", train.columns)

    print("Dataset sizes:", len(train), len(validation), len(test))
    summary = pd.DataFrame({
        "train": train[TARGET].value_counts(normalize=True),
        "validation": validation[TARGET].value_counts(normalize=True),
        "test": test[TARGET].value_counts(normalize=True),
    }).round(3)
    print("\nClass distribution:\n", summary)

    if all_problems:
        print("\nPROBLEMS FOUND:")
        for problem in all_problems:
            print(" -", problem)
        return False
    print("\nAll data checks passed.")
    return True


if __name__ == "__main__":
    ok = validate_all(
        pd.read_csv("data/processed/Train.csv"),
        pd.read_csv("data/processed/validation.csv"),
        pd.read_csv("data/processed/test.csv"),
    )
    raise SystemExit(0 if ok else 1)
