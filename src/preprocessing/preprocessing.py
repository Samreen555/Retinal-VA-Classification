"""Leakage-aware preprocessing for longitudinal retinal VA classification.

Steps (all imputers / encoders are fitted on the training split only):
    1. add longitudinal per-patient features (see below)        [prepare_raw_data]
    2. drop rows with a missing target (grouped_VA)              [prepare_raw_data]
    3. add the indicator `retinal_measurements_missing` (only if the column is absent)
    4. (optional) add clinical features: total fluid load and fluid-to-thickness ratio
    5. median-impute the numeric columns
    6. most-frequent-impute and ordinal-encode `grouped_age`
    7. one-hot encode Eye, FirstTreatedEye, Gender, grouped_ethnicity

Longitudinal columns (added by `add_longitudinal_features`, per patient ID, visits
ordered by DaysSinceBaseline; they only look at the current and EARLIER visits of the
same patient, never at the target and never at other patients):
    visit_number                          1, 2, 3, ... position of the visit in the patient's history
    days_since_first_visit                DaysSinceBaseline - earliest DaysSinceBaseline of that patient
    change_from_baseline_<retinal_col>    current value - patient's first available (non-missing) value,
                                          for each of the 8 retinal columns. NaN when the current scan is
                                          missing (median-imputed later, like the raw retinal columns).
They are computed BEFORE rows with a missing target are dropped, so the visit count
reflects the real visit history. Because every patient lives in exactly one split,
this causes no train/validation/test leakage.

The same `add_engineered_features` function is used by src/predict.py, so the GUI
builds exactly the same engineered features as training.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

# ---------------------------------------------------------------- switches
# Clinical features tested on this dataset gave no accuracy gain (see report), so
# they are OFF by default. Set to True only if you want them; then re-run
#   python -m src.preprocessing.make_splits
# and retrain all models.
USE_ENGINEERED_FEATURES = False

# Per-patient longitudinal features (visit_number, days_since_first_visit,
# change_from_baseline_*). After changing this switch, re-run make_splits and retrain.
USE_LONGITUDINAL_FEATURES = True

TARGET = "grouped_VA"
ID_COLUMN = "ID"
RETINAL_COLUMNS = [
    "Neurosensory", "RPE", "IRF", "SRF", "SHRM",
    "Drusenoid_PED", "Serous_PED", "Fibrovascular_PED",
]
FLUID_COLUMNS = ["IRF", "SRF", "SHRM", "Serous_PED", "Fibrovascular_PED"]
ENGINEERED_COLUMNS = ["total_fluid_load", "fluid_to_thickness_ratio"] if USE_ENGINEERED_FEATURES else []
CHANGE_COLUMNS = [f"change_from_baseline_{c}" for c in RETINAL_COLUMNS]
LONGITUDINAL_COLUMNS = (
    ["visit_number", "days_since_first_visit"] + CHANGE_COLUMNS if USE_LONGITUDINAL_FEATURES else []
)
NOMINAL_COLUMNS = ["Eye", "FirstTreatedEye", "Gender", "grouped_ethnicity"]
ORDINAL_COLUMN = "grouped_age"
AGE_ORDER = ["50-59", "60-69", "70-79", "ge80"]

NUMERIC_COLUMNS = (
    ["DaysSinceBaseline"] + RETINAL_COLUMNS + ["retinal_measurements_missing"]
    + LONGITUDINAL_COLUMNS + ENGINEERED_COLUMNS
)
RAW_FEATURE_COLUMNS = (
    ["DaysSinceBaseline", "Eye", "FirstTreatedEye", "Gender"]
    + RETINAL_COLUMNS
    + ["grouped_ethnicity", "grouped_age", "retinal_measurements_missing"]
    + LONGITUDINAL_COLUMNS
    + ENGINEERED_COLUMNS
)


def add_longitudinal_features(dataset: pd.DataFrame) -> pd.DataFrame:
    """Add per-patient visit-history features (no-op when USE_LONGITUDINAL_FEATURES is False).

    Returns a copy with the columns listed in LONGITUDINAL_COLUMNS; row order and
    index are unchanged. Requires the ID and DaysSinceBaseline columns.
    """
    if not USE_LONGITUDINAL_FEATURES:
        return dataset
    for column in (ID_COLUMN, "DaysSinceBaseline", *RETINAL_COLUMNS):
        if column not in dataset.columns:
            raise KeyError(f"add_longitudinal_features needs column '{column}'")
    if not dataset.index.is_unique:
        raise ValueError("add_longitudinal_features needs a unique index (use reset_index(drop=True)).")

    frame = dataset.copy()
    # stable sort: ties on DaysSinceBaseline keep their original file order
    ordered = frame.sort_values([ID_COLUMN, "DaysSinceBaseline"], kind="mergesort")
    by_patient = ordered.groupby(ID_COLUMN, sort=False)

    new = pd.DataFrame(index=ordered.index)
    new["visit_number"] = by_patient.cumcount() + 1
    new["days_since_first_visit"] = (
        ordered["DaysSinceBaseline"] - by_patient["DaysSinceBaseline"].transform("min")
    )
    for column in RETINAL_COLUMNS:
        # groupby.first() skips NaN -> the baseline is the first visit WITH a scan
        baseline = by_patient[column].transform("first")
        new[f"change_from_baseline_{column}"] = ordered[column] - baseline

    return frame.join(new)  # aligned on index, so the original row order is kept


def add_engineered_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add clinical features (no-op when USE_ENGINEERED_FEATURES is False).

    min_count=1 keeps the feature missing (NaN) when there is no retinal scan,
    instead of turning it into a misleading 0.
    """
    if not USE_ENGINEERED_FEATURES:
        return frame
    frame = frame.copy()
    frame["total_fluid_load"] = frame[FLUID_COLUMNS].sum(axis=1, min_count=1)
    frame["fluid_to_thickness_ratio"] = frame["total_fluid_load"] / (frame["Neurosensory"] + 1e-5)
    return frame


def prepare_raw_data(dataset: pd.DataFrame) -> pd.DataFrame:
    required = [ID_COLUMN, TARGET, "DaysSinceBaseline", "Eye", "FirstTreatedEye", "Gender",
                "grouped_ethnicity", "grouped_age"] + RETINAL_COLUMNS
    missing = [column for column in required if column not in dataset.columns]
    if missing:
        raise KeyError(f"Missing required raw columns: {missing}")

    # longitudinal features first: they need the full visit history of each patient
    dataset = add_longitudinal_features(dataset)
    dataset = dataset.dropna(subset=[TARGET]).copy()

    # only compute the indicator when the raw frame does not already provide it
    if "retinal_measurements_missing" not in dataset.columns:
        dataset["retinal_measurements_missing"] = dataset[RETINAL_COLUMNS].isna().all(axis=1).astype(int)
    return add_engineered_features(dataset)


def split_features_target(dataset: pd.DataFrame):
    X = dataset.drop(columns=[ID_COLUMN, TARGET])
    return X, dataset[TARGET], dataset[ID_COLUMN]


def patient_split(X, y, groups, test_size, random_state=42):
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    first_idx, second_idx = next(splitter.split(X, y, groups))
    return first_idx, second_idx


def build_preprocessor() -> ColumnTransformer:
    age_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OrdinalEncoder(categories=[AGE_ORDER], handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", SimpleImputer(strategy="median"), NUMERIC_COLUMNS),
            ("nominal", OneHotEncoder(handle_unknown="ignore", sparse_output=False), NOMINAL_COLUMNS),
            ("age", age_pipeline, [ORDINAL_COLUMN]),
        ],
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


def make_processed_frame(preprocessor, X, y, groups=None) -> pd.DataFrame:
    """Transform X; keep the patient ID as metadata (never as a model feature)."""
    transformed = preprocessor.transform(X[RAW_FEATURE_COLUMNS])
    frame = pd.DataFrame(transformed, index=X.index, columns=preprocessor.get_feature_names_out())
    if groups is not None:
        frame[ID_COLUMN] = groups.loc[X.index].values if hasattr(groups, "loc") else list(groups)
    frame[TARGET] = y.loc[X.index].values if hasattr(y, "loc") else list(y)
    return frame