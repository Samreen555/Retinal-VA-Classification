import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.model_comparison import (  # noqa: E402
    PARAM_DISTRIBUTIONS, cross_validate_models, get_models, tune_model,
)

CLASSES = ["0-35", "36-52", "53-69", "ge70"]


@pytest.fixture()
def data():
    rng = np.random.default_rng(0)
    n = 480
    X = pd.DataFrame({
        "DaysSinceBaseline": rng.integers(-100, 500, n).astype(float),
        "Neurosensory": rng.random(n) * 1e6,
        "RPE": rng.random(n) * 1e5,
        "IRF": rng.random(n) * 1e3,
        "SRF": rng.random(n) * 1e3,
        "SHRM": rng.random(n) * 1e3,
        "Drusenoid_PED": rng.random(n) * 1e3,
        "Serous_PED": rng.random(n) * 1e3,
        "Fibrovascular_PED": rng.random(n) * 1e3,
        "retinal_measurements_missing": 0.0,
        "grouped_age": rng.integers(0, 4, n).astype(float),
    })
    y = pd.Series(rng.choice(CLASSES, n))
    groups = pd.Series(np.repeat(np.arange(n // 6), 6))
    return X, y, groups


def small_models():
    return {
        "Tree A": Pipeline([("classifier", DecisionTreeClassifier(max_depth=3, random_state=0))]),
        "Tree B": Pipeline([("classifier", DecisionTreeClassifier(max_depth=6, random_state=0))]),
    }


def test_cross_validate_models_returns_expected_table(data, tmp_path):
    X, y, groups = data
    out = tmp_path / "cv.csv"
    result = cross_validate_models(small_models(), X, y, groups, n_splits=3, save_path=str(out))

    assert set(result["Model"]) == {"Tree A", "Tree B"}
    for column in ["CV Accuracy", "CV Accuracy Std", "CV Balanced Accuracy", "CV Macro F1", "CV Macro F1 Std"]:
        assert column in result.columns
    assert result["CV Accuracy"].between(0, 1).all()
    assert result["CV Macro F1"].between(0, 1).all()
    assert (result["CV Macro F1 Std"] >= 0).all()
    assert result["CV Macro F1"].is_monotonic_decreasing      # sorted best first
    assert out.exists()
    assert len(pd.read_csv(out)) == 2


def test_cross_validate_models_rejects_misaligned_groups(data):
    X, y, groups = data
    with pytest.raises(ValueError, match="patient ID"):
        cross_validate_models(small_models(), X, y, groups.iloc[:-1], n_splits=3, save_path=None)
    with pytest.raises(ValueError):
        cross_validate_models(small_models(), X, y, None, n_splits=3, save_path=None)


def test_cross_validate_models_does_not_modify_input_models(data):
    X, y, groups = data
    models = small_models()
    cross_validate_models(models, X, y, groups, n_splits=3, save_path=None)
    # sklearn clones internally, so the originals stay unfitted
    assert not hasattr(models["Tree A"].steps[-1][1], "tree_")


def test_all_tuning_parameter_names_exist_on_models():
    for name, grid in PARAM_DISTRIBUTIONS.items():
        valid = get_models()[name].get_params()
        assert [p for p in grid if p not in valid] == [], name


def test_tune_model_saves_results_and_returns_fitted_model(data, tmp_path, monkeypatch):
    X, y, groups = data
    monkeypatch.chdir(tmp_path)
    best, results = tune_model("Decision Tree", X, y, groups, max_trials=2, n_splits=3)
    assert hasattr(best.steps[-1][1], "tree_")
    assert "CV Macro F1" in results.columns and len(results) == 2
    saved = pd.read_csv(tmp_path / "results" / "metrics" / "grouped_cv_tuning_results.csv")
    assert (saved["Model"] == "Decision Tree").all()
