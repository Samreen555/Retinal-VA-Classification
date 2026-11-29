import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing.data_validation import (  # noqa: E402
    check_ids_match_groups, check_patient_disjointness, load_split_groups,
    validate_all, validate_split,
)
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


def make_frame(ids, seed=0):
    """Small processed-style frame with an ID column, two features and a target."""
    rng = np.random.default_rng(seed)
    n = len(ids)
    return pd.DataFrame({
        "a": rng.random(n),
        "b": rng.random(n),
        "ID": ids,
        "grouped_VA": rng.choice(["0-35", "36-52", "53-69", "ge70"], n),
    })


def write_groups(path, train, validation, test):
    path.write_text(json.dumps({"train": train, "validation": validation, "test": test}))
    return path


# ---------------------------------------------------------------- preprocessing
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


# ---------------------------------------------------------------- data validation
def test_validate_split_flags_problems():
    good = pd.DataFrame({"a": [1.0, 2.0], "grouped_VA": ["ge70", "0-35"]})
    assert validate_split(good, "good") == []
    bad = pd.DataFrame({"a": [1.0, np.nan], "grouped_VA": ["ge70", "zzz"]})
    assert len(validate_split(bad, "bad")) >= 2


def test_validate_split_ignores_id_column():
    frame = make_frame([1, 2, 3])
    frame["ID"] = ["x", "y", "z"]          # a non-numeric ID must not count as a feature
    assert validate_split(frame, "f") == []


def test_validate_split_flags_column_mismatch_with_id():
    train = make_frame([1, 2])
    other = make_frame([3, 4]).drop(columns=["ID"])
    assert any("columns differ" in p for p in validate_split(other, "val", train.columns))


def test_disjoint_groups_pass():
    groups = {"train": {1, 2}, "validation": {3}, "test": {4}}
    assert check_patient_disjointness(groups) == []


def test_overlapping_groups_are_reported():
    groups = {"train": {1, 2}, "validation": {2, 3}, "test": {3, 4}}
    problems = check_patient_disjointness(groups)
    assert len(problems) == 2
    assert any("train and validation" in p for p in problems)
    assert any("validation and test" in p for p in problems)


def test_load_split_groups_missing_file_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="make_splits"):
        load_split_groups(tmp_path / "nope.json")


def test_load_split_groups_missing_split_key(tmp_path):
    path = tmp_path / "g.json"
    path.write_text(json.dumps({"train": [1], "test": [2]}))
    with pytest.raises(KeyError):
        load_split_groups(path)


def test_ids_match_groups_detects_mismatch():
    groups = {"train": {1, 2}, "validation": {3}, "test": {4}}
    frames = {"train": make_frame([1, 2, 2]), "validation": make_frame([3]), "test": make_frame([4, 5])}
    assert check_ids_match_groups(frames, groups) == ["test: ID column does not match split_groups.json"]


def test_validate_all_passes_with_consistent_groups(tmp_path):
    train, val, test = make_frame([1, 1, 2, 2, 3], 1), make_frame([10, 10, 11], 2), make_frame([20, 21, 21], 3)
    path = write_groups(tmp_path / "g.json", [1, 2, 3], [10, 11], [20, 21])
    assert validate_all(train, val, test, groups_path=str(path))


def test_validate_all_fails_on_patient_overlap(tmp_path):
    train, val, test = make_frame([1, 2]), make_frame([2, 3]), make_frame([4])
    path = write_groups(tmp_path / "g.json", [1, 2], [2, 3], [4])
    assert not validate_all(train, val, test, groups_path=str(path))


def test_validate_all_fails_when_groups_file_missing(tmp_path):
    train, val, test = make_frame([1, 2]), make_frame([3]), make_frame([4])
    assert not validate_all(train, val, test, groups_path=str(tmp_path / "missing.json"))