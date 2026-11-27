"""Checks for the processed datasets (run before training).

    python -m src.preprocessing.data_validation

Besides the usual quality checks, this verifies that no patient appears in more
than one split, using data/processed/split_groups.json written by make_splits.
"""

from __future__ import annotations

import json
import os
from itertools import combinations

import numpy as np
import pandas as pd

TARGET = "grouped_VA"
ID_COLUMN = "ID"
EXPECTED_CLASSES = {"0-35", "36-52", "53-69", "ge70"}
GROUPS_PATH = "data/processed/split_groups.json"
SPLIT_NAMES = ("train", "validation", "test")


def validate_split(frame: pd.DataFrame, name: str, reference_columns=None) -> list:
    """Return a list of problems found in one processed dataset (empty = OK)."""
    problems = []

    if TARGET not in frame.columns:
        return [f"{name}: target column '{TARGET}' is missing"]

    # the patient ID is metadata, not a feature
    features = frame.drop(columns=[c for c in (TARGET, ID_COLUMN) if c in frame.columns])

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


def load_split_groups(path: str = GROUPS_PATH) -> dict:
    """Load {split: set(IDs)} written by make_splits."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run `python -m src.preprocessing.make_splits` first."
        )
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    missing = [s for s in SPLIT_NAMES if s not in raw]
    if missing:
        raise KeyError(f"{path} is missing splits: {missing}")
    return {split: {int(i) for i in raw[split]} for split in SPLIT_NAMES}


def check_patient_disjointness(groups: dict) -> list:
    """Return problems if any patient ID appears in more than one split."""
    problems = []
    for a, b in combinations(SPLIT_NAMES, 2):
        overlap = groups[a] & groups[b]
        if overlap:
            problems.append(
                f"patient overlap between {a} and {b}: {len(overlap)} IDs "
                f"(e.g. {sorted(overlap)[:5]})"
            )
    return problems


def check_ids_match_groups(frames: dict, groups: dict) -> list:
    """If a CSV carries an ID column, it must contain exactly the IDs recorded for that split."""
    problems = []
    for split, frame in frames.items():
        if ID_COLUMN not in frame.columns:
            continue
        if set(frame[ID_COLUMN].astype(int)) != groups[split]:
            problems.append(f"{split}: ID column does not match split_groups.json")
    return problems


def validate_all(train: pd.DataFrame, validation: pd.DataFrame, test: pd.DataFrame,
                 groups_path: str = GROUPS_PATH) -> bool:
    """Validate the three splits, print a summary and return True if all pass."""
    all_problems = []
    all_problems += validate_split(train, "train")
    all_problems += validate_split(validation, "validation", train.columns)
    all_problems += validate_split(test, "test", train.columns)

    # patient disjointness (no row-wise leakage across splits)
    try:
        groups = load_split_groups(groups_path)
    except (FileNotFoundError, KeyError) as error:
        all_problems.append(f"patient disjointness could not be verified: {error}")
    else:
        all_problems += check_patient_disjointness(groups)
        all_problems += check_ids_match_groups(
            {"train": train, "validation": validation, "test": test}, groups
        )
        print("Patients per split:", {s: len(groups[s]) for s in SPLIT_NAMES})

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
    print("\nAll data checks passed (patients are disjoint across splits).")
    return True


if __name__ == "__main__":
    ok = validate_all(
        pd.read_csv("data/processed/Train.csv"),
        pd.read_csv("data/processed/validation.csv"),
        pd.read_csv("data/processed/test.csv"),
    )
    raise SystemExit(0 if ok else 1)