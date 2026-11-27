"""Create Train.csv, validation.csv, test.csv, split_groups.json and the preprocessing pipeline.

Run from the project root:
    python -m src.preprocessing.make_splits

Splits (all by patient ID, so no patient appears in two sets):
    test        20% of patients  (same patients as the EDA notebook: random_state=42)
    validation  12.5% of the remaining patients (about 10% of all patients)
    train       the rest (about 70%)

The preprocessing pipeline is fitted on the training part only, then applied
to validation and test.

Outputs in data/processed/:
    Train.csv, validation.csv, test.csv   (contain an `ID` column used ONLY to group
                                           cross-validation folds; it is dropped before
                                           fitting and is never a model feature)
    split_groups.json                      {"train": [IDs], "validation": [IDs], "test": [IDs]}
"""

from __future__ import annotations

import argparse
import json
import os

import joblib
import pandas as pd

from src.preprocessing.preprocessing import (
    RAW_FEATURE_COLUMNS,
    build_preprocessor,
    make_processed_frame,
    patient_split,
    prepare_raw_data,
    split_features_target,
)

GROUPS_FILENAME = "split_groups.json"


def find_raw_csv(path):
    candidates = [path, "data/raw/AMD_longitudinal_MEH_v4.csv", "data/AMD_longitudinal_MEH_v4.csv"]
    for candidate in candidates:
        if candidate and os.path.exists(candidate):
            return candidate
    raise FileNotFoundError("Raw CSV not found. Pass --raw path/to/AMD_longitudinal_MEH_v4.csv")


def main(raw_path=None, output_dir="data/processed", pipeline_path="models/preprocessing_pipeline.pkl"):
    raw = pd.read_csv(find_raw_csv(raw_path))
    dataset = prepare_raw_data(raw)
    X, y, groups = split_features_target(dataset)

    # 1) test set: identical to the one from the EDA notebook
    trainval_idx, test_idx = patient_split(X, y, groups, test_size=0.2, random_state=42)

    # 2) validation set carved out of the remaining patients
    X_tv, y_tv, g_tv = X.iloc[trainval_idx], y.iloc[trainval_idx], groups.iloc[trainval_idx]
    train_rel, val_rel = patient_split(X_tv, y_tv, g_tv, test_size=0.125, random_state=42)

    X_train, y_train = X_tv.iloc[train_rel], y_tv.iloc[train_rel]
    X_val, y_val = X_tv.iloc[val_rel], y_tv.iloc[val_rel]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

    # no patient may appear in two sets
    ids = {
        "train": set(g_tv.iloc[train_rel]),
        "validation": set(g_tv.iloc[val_rel]),
        "test": set(groups.iloc[test_idx]),
    }
    assert not (ids["train"] & ids["validation"]), "train/validation patient overlap"
    assert not (ids["train"] & ids["test"]), "train/test patient overlap"
    assert not (ids["validation"] & ids["test"]), "validation/test patient overlap"

    # 3) fit preprocessing on training data only
    preprocessor = build_preprocessor().fit(X_train[RAW_FEATURE_COLUMNS])

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(pipeline_path) or ".", exist_ok=True)
    for name, features, target in [
        ("Train", X_train, y_train),
        ("validation", X_val, y_val),
        ("test", X_test, y_test),
    ]:
        # groups -> the CSV keeps the patient ID (metadata for grouped CV, not a feature)
        frame = make_processed_frame(preprocessor, features, target, groups)
        frame.to_csv(os.path.join(output_dir, f"{name}.csv"), index=False)
        print(f"{name:<11} rows={len(frame):>6}  patients={len(ids[name.lower()]):>5}")

    # 4) record which patients belong to which split (used by data_validation)
    groups_json = {split: sorted(int(i) for i in members) for split, members in ids.items()}
    with open(os.path.join(output_dir, GROUPS_FILENAME), "w", encoding="utf-8") as f:
        json.dump(groups_json, f)
    print("Saved split groups:", os.path.join(output_dir, GROUPS_FILENAME))

    joblib.dump(preprocessor, pipeline_path)
    print("Saved preprocessing pipeline:", pipeline_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default=None, help="path to AMD_longitudinal_MEH_v4.csv")
    args = parser.parse_args()
    main(args.raw)