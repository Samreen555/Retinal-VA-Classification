import math
import sys
import importlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.preprocessing.preprocessing import LONGITUDINAL_COLUMNS
from src.preprocessing.preprocessing import (
    AGE_ORDER, RAW_FEATURE_COLUMNS, RETINAL_COLUMNS, build_preprocessor,
    make_processed_frame, prepare_raw_data, split_features_target,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gui.validation import CATEGORICAL_OPTIONS, RETINAL_FEATURES, validate_inputs  # noqa: E402
from src.predict import FEATURE_COLUMNS, VAPredictor  # noqa: E402

CLASSES = ["0-35", "36-52", "53-69", "ge70"]


def valid_form(**overrides):
    form = {
        "Eye": "Left",
        "FirstTreatedEye": "Both",
        "Gender": "Female",
        "grouped_ethnicity": "White",
        "grouped_age": "ge80",
        "DaysSinceBaseline": "0",
        "visit_number": "1",
        "days_since_first_visit": "0",
    }
    form.update({feature: "1" for feature in RETINAL_FEATURES})
    form.update(overrides)
    return form


# ---------------------------------------------------------------- validation
def test_valid_form_passes():
    result = validate_inputs(valid_form())
    assert result.ok
    assert result.cleaned["retinal_measurements_missing"] == 0
    assert result.cleaned["DaysSinceBaseline"] == 0


def test_all_retinal_blank_sets_missing_indicator():
    blanks = {feature: "" for feature in RETINAL_FEATURES}
    result = validate_inputs(valid_form(**blanks))
    assert result.ok
    assert result.cleaned["retinal_measurements_missing"] == 1
    assert all(math.isnan(result.cleaned[f]) for f in RETINAL_FEATURES)


def test_partial_retinal_is_rejected():
    result = validate_inputs(valid_form(RPE=""))
    assert not result.ok


def test_invalid_category_rejected():
    assert not validate_inputs(valid_form(Gender="Unknown")).ok


def test_missing_category_rejected():
    assert not validate_inputs(valid_form(Eye="")).ok


def test_negative_retinal_value_rejected():
    assert not validate_inputs(valid_form(IRF="-1")).ok

def test_too_large_retinal_value_rejected():
    assert not validate_inputs(valid_form(IRF="3e7")).ok

def test_non_numeric_inputs_rejected():
    assert not validate_inputs(valid_form(DaysSinceBaseline="abc")).ok
    assert not validate_inputs(valid_form(SRF="x")).ok


def test_fractional_days_rejected():
    assert not validate_inputs(valid_form(DaysSinceBaseline="3.5")).ok


# ---------------------------------------------------------------- prediction
@pytest.fixture()
def artifacts(tmp_path):
    rng = np.random.default_rng(0)
    n = 300
    data = {"DaysSinceBaseline": rng.integers(-100, 1000, n)}
    for name, options in CATEGORICAL_OPTIONS.items():
        data[name] = rng.choice(options, n)
    for feature in RETINAL_FEATURES:
        data[feature] = rng.random(n)
    for c in LONGITUDINAL_COLUMNS:
        data[c] = rng.random(n)
    frame = pd.DataFrame(data)
    frame["retinal_measurements_missing"] = 0
    frame = frame[FEATURE_COLUMNS]
    y = rng.choice(CLASSES, n)

    categorical = list(CATEGORICAL_OPTIONS)
    numeric = [c for c in FEATURE_COLUMNS if c not in categorical]
    pipeline = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
            ("num", Pipeline([("imp", SimpleImputer()), ("sc", StandardScaler())]), numeric),
        ]
    ).set_output(transform="pandas")
    transformed = pipeline.fit_transform(frame)
    model = LogisticRegression(max_iter=500).fit(transformed, y)

    model_path = tmp_path / "best_model.pkl"
    pipeline_path = tmp_path / "preprocessing_pipeline.pkl"
    joblib.dump(model, model_path)
    joblib.dump(pipeline, pipeline_path)
    return model_path, pipeline_path


def test_end_to_end_prediction(artifacts):
    model_path, pipeline_path = artifacts
    cleaned = validate_inputs(valid_form()).cleaned
    output = VAPredictor(model_path, pipeline_path).predict(cleaned)

    assert output["label"] in CLASSES
    assert output["probabilities"] is not None
    assert abs(sum(output["probabilities"].values()) - 1.0) < 1e-6


def test_prediction_with_missing_retinal_scan(artifacts):
    model_path, pipeline_path = artifacts
    blanks = {feature: "" for feature in RETINAL_FEATURES}
    cleaned = validate_inputs(valid_form(**blanks)).cleaned
    output = VAPredictor(model_path, pipeline_path).predict(cleaned)
    assert output["label"] in CLASSES


def test_missing_model_file_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        VAPredictor(tmp_path / "nope.pkl", tmp_path / "nope2.pkl")

@pytest.mark.parametrize("module_name", ["logistic_regression", "random_forest"])
def test_real_pipeline_model_end_to_end(tmp_path, module_name):
    """Real preprocessing pipeline + real create_model() -> joblib -> VAPredictor.predict()."""
    rng = np.random.default_rng(1)
    n = 400
    raw = pd.DataFrame({
        "ID": np.repeat(np.arange(n // 4), 4),
        "DaysSinceBaseline": rng.integers(-100, 600, n),
        "Eye": rng.choice(CATEGORICAL_OPTIONS["Eye"], n),
        "FirstTreatedEye": rng.choice(CATEGORICAL_OPTIONS["FirstTreatedEye"], n),
        "Gender": rng.choice(CATEGORICAL_OPTIONS["Gender"], n),
        "grouped_ethnicity": rng.choice(CATEGORICAL_OPTIONS["grouped_ethnicity"], n),
        "grouped_age": rng.choice(AGE_ORDER, n),
        "grouped_VA": rng.choice(CLASSES, n),
    })
    for column in RETINAL_COLUMNS:
        raw[column] = rng.random(n) * 1000
    raw.loc[:29, RETINAL_COLUMNS] = np.nan        # visits without a retinal scan

    # Train.csv-shaped frame: processed features + ID (metadata) + grouped_VA
    X, y, groups = split_features_target(prepare_raw_data(raw))
    preprocessor = build_preprocessor().fit(X[RAW_FEATURE_COLUMNS])
    frame = make_processed_frame(preprocessor, X, y, groups)
    X_train = frame.drop(columns=["ID", "grouped_VA"])   # ID is never a feature
    y_train = frame["grouped_VA"]

    # real model from src.models, fitted exactly as in training
    model = importlib.import_module(f"src.models.{module_name}").create_model()
    assert model.steps[-1][0] == "classifier"
    if module_name == "random_forest":
        model.set_params(classifier__n_estimators=25)     # keep the test fast
    model.fit(X_train, y_train)

    model_path = tmp_path / "best_model.pkl"
    pipeline_path = tmp_path / "preprocessing_pipeline.pkl"
    joblib.dump(model, model_path)
    joblib.dump(preprocessor, pipeline_path)

    predictor = VAPredictor(model_path, pipeline_path)

    # (a) visit with a scan, (b) visit without a scan
    blanks = {feature: "" for feature in RETINAL_FEATURES}
    for form in (valid_form(), valid_form(**blanks)):
        validation = validate_inputs(form)
        assert validation.ok, validation.errors
        output = predictor.predict(validation.cleaned)

        assert output["label"] in CLASSES
        assert output["probabilities"] is not None
        assert set(output["probabilities"]) <= set(CLASSES)
        assert abs(sum(output["probabilities"].values()) - 1.0) < 1e-6