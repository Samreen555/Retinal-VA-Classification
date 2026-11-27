import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing.data_validation import validate_split  # noqa: E402
from src.preprocessing.preprocessing import (  # noqa: E402
    AGE_ORDER, RAW_FEATURE_COLUMNS, RETINAL_COLUMNS, build_preprocessor,
    prepare_raw_data, split_features_target, patient_split,
)


def make_raw(n=200, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "ID": np.repeat(np.arange(n // 4), 4),
        "DaysSinceBaseline": rng.integers(-100, 500, n),
        "Eye": rng.choice(["Left", "Right"], n),
        "FirstTreatedEye": rng.choice(["Left", "Right", "Both"], n),
        "Gender": rng.choice(["Female", "Male"], n),
        "grouped_ethnicity": rng.choice(["White", "Asian", "Black", "Other or unknown"], n),
        "grouped_age": rng.choice(AGE_ORDER, n),
        "grouped_VA": rng.choice(["0-35", "36-52", "53-69", "ge70"], n),
    })
    for column in RETINAL_COLUMNS:
        frame[column] = rng.random(n) * 1000
    frame.loc[:29, RETINAL_COLUMNS] = np.nan      # rows without a retinal scan
    frame.loc[40, "grouped_VA"] = np.nan           # row with missing target
    frame.loc[50, "grouped_age"] = np.nan
    return frame


def test_missing_target_rows_are_dropped_and_indicator_added():
    prepared = prepare_raw_data(make_raw())
    assert prepared["grouped_VA"].isnull().sum() == 0
    assert prepared["retinal_measurements_missing"].sum() == 30


def test_patient_split_has_no_overlap():
    X, y, groups = split_features_target(prepare_raw_data(make_raw()))
    train_idx, test_idx = patient_split(X, y, groups, 0.25)
    assert not set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])


def test_preprocessor_output_has_no_missing_values_and_encodes_age():
    X, y, groups = split_features_target(prepare_raw_data(make_raw()))
    output = build_preprocessor().fit_transform(X[RAW_FEATURE_COLUMNS])
    assert not output.isnull().any().any()
    assert set(output["grouped_age"].unique()) <= {0.0, 1.0, 2.0, 3.0}
    assert "Eye_Left" in output.columns and "Gender_Male" in output.columns


def test_unseen_category_does_not_crash():
    X, y, groups = split_features_target(prepare_raw_data(make_raw()))
    pre = build_preprocessor().fit(X[RAW_FEATURE_COLUMNS])
    row = X[RAW_FEATURE_COLUMNS].iloc[[0]].copy()
    row["Gender"] = "Other"
    assert pre.transform(row).shape[0] == 1


def test_validate_split_flags_problems():
    good = pd.DataFrame({"a": [1.0, 2.0], "grouped_VA": ["ge70", "0-35"]})
    assert validate_split(good, "good") == []
    bad = pd.DataFrame({"a": [1.0, np.nan], "grouped_VA": ["ge70", "zzz"]})
    assert len(validate_split(bad, "bad")) >= 2
