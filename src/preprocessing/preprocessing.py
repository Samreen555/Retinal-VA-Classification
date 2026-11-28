"""Leakage-aware preprocessing for longitudinal retinal VA classification.

Steps (all imputers / encoders are fitted on the training split only):
    1. drop rows with a missing target (grouped_VA)
    2. add the indicator `retinal_measurements_missing` (only if the column is absent)
    3. (optional) add clinical features: total fluid load and fluid-to-thickness ratio
    4. median-impute the numeric columns
    5. most-frequent-impute and ordinal-encode `grouped_age`
    6. one-hot encode Eye, FirstTreatedEye, Gender, grouped_ethnicity

The same `add_engineered_features` function is used by src/predict.py, so the GUI
builds exactly the same features as training.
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

TARGET = "grouped_VA"
ID_COLUMN = "ID"
RETINAL_COLUMNS = [
    "Neurosensory", "RPE", "IRF", "SRF", "SHRM",
    "Drusenoid_PED", "Serous_PED", "Fibrovascular_PED",
]
FLUID_COLUMNS = ["IRF", "SRF", "SHRM", "Serous_PED", "Fibrovascular_PED"]
ENGINEERED_COLUMNS = ["total_fluid_load", "fluid_to_thickness_ratio"] if USE_ENGINEERED_FEATURES else []
NOMINAL_COLUMNS = ["Eye", "FirstTreatedEye", "Gender", "grouped_ethnicity"]
ORDINAL_COLUMN = "grouped_age"
AGE_ORDER = ["50-59", "60-69", "70-79", "ge80"]

NUMERIC_COLUMNS = (
    ["DaysSinceBaseline"] + RETINAL_COLUMNS + ["retinal_measurements_missing"] + ENGINEERED_COLUMNS
)
RAW_FEATURE_COLUMNS = (
    ["DaysSinceBaseline", "Eye", "FirstTreatedEye", "Gender"]
    + RETINAL_COLUMNS
    + ["grouped_ethnicity", "grouped_age", "retinal_measurements_missing"]
    + ENGINEERED_COLUMNS
)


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