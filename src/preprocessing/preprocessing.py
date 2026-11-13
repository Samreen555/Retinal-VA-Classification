"""Preprocessing for the Retinal VA project.

This module turns the manual steps from the EDA / preprocessing notebook into
one reusable, saveable scikit-learn pipeline:

    1. drop rows with a missing target (grouped_VA)
    2. add the binary indicator `retinal_measurements_missing`
    3. median-impute the eight retinal measurements
    4. most-frequent-impute `grouped_age`
    5. one-hot encode Eye, FirstTreatedEye, Gender, grouped_ethnicity
    6. ordinal-encode grouped_age (50-59 < 60-69 < 70-79 < ge80)

The fitted pipeline is saved as models/preprocessing_pipeline.pkl and is used
by the GUI so that new patient data is transformed exactly like the training data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

TARGET = "grouped_VA"
ID_COLUMN = "ID"

RETINAL_COLUMNS = [
    "Neurosensory", "RPE", "IRF", "SRF",
    "SHRM", "Drusenoid_PED", "Serous_PED", "Fibrovascular_PED",
]
NOMINAL_COLUMNS = ["Eye", "FirstTreatedEye", "Gender", "grouped_ethnicity"]
ORDINAL_COLUMN = "grouped_age"
AGE_ORDER = ["50-59", "60-69", "70-79", "ge80"]

# numeric block (order matches the processed CSVs)
NUMERIC_COLUMNS = ["DaysSinceBaseline"] + RETINAL_COLUMNS + ["retinal_measurements_missing"]

# raw feature columns the pipeline expects (same as X in the EDA notebook)
RAW_FEATURE_COLUMNS = (
    ["DaysSinceBaseline", "Eye", "FirstTreatedEye", "Gender"]
    + RETINAL_COLUMNS
    + ["grouped_ethnicity", "grouped_age", "retinal_measurements_missing"]
)


def prepare_raw_data(dataset: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with missing target and add the retinal missingness indicator."""
    dataset = dataset.dropna(subset=[TARGET]).copy()
    dataset["retinal_measurements_missing"] = (
        dataset[RETINAL_COLUMNS].isnull().all(axis=1).astype(int)
    )
    return dataset


def split_features_target(dataset: pd.DataFrame):
    """Return X (raw features), y (target) and groups (patient IDs)."""
    X = dataset.drop(columns=[ID_COLUMN, TARGET])
    return X, dataset[TARGET], dataset[ID_COLUMN]


def patient_split(X, y, groups, test_size, random_state=42):
    """Single patient-level split: no patient appears in both parts."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    first_idx, second_idx = next(splitter.split(X, y, groups))
    return first_idx, second_idx


def build_preprocessor() -> ColumnTransformer:
    """Unfitted preprocessing pipeline. Fit on the training data only."""
    age_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OrdinalEncoder(categories=[AGE_ORDER])),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            # DaysSinceBaseline and the indicator have no gaps, so the median
            # imputer only changes the eight retinal columns.
            ("numeric", SimpleImputer(strategy="median"), NUMERIC_COLUMNS),
            ("nominal", OneHotEncoder(handle_unknown="ignore", sparse_output=False), NOMINAL_COLUMNS),
            ("age", age_pipeline, [ORDINAL_COLUMN]),
        ],
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


def make_processed_frame(preprocessor, X, y) -> pd.DataFrame:
    """Transform raw features and attach the target column."""
    transformed = preprocessor.transform(X[RAW_FEATURE_COLUMNS])
    transformed = pd.DataFrame(transformed, index=X.index)
    transformed.columns = preprocessor.get_feature_names_out()
    transformed[TARGET] = y.values
    return transformed
