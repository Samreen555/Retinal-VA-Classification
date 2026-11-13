"""Train all candidate models, compare them, pick and save the best one.

Run everything from the project root so the relative paths
(models/, results/) resolve correctly.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import time

import joblib
import pandas as pd
from sklearn.model_selection import ParameterGrid

from src.evaluation.evaluate_models import evaluate_model, plot_model_comparison, slugify
from src.models.decision_tree import create_model as decision_tree_model
from src.models.logistic_regression import create_model as logistic_model
from src.models.random_forest import create_model as random_forest_model

TARGET_COLUMN = "grouped_VA"

# Small search spaces (tuned on the patient-disjoint validation set)
PARAM_GRIDS = {
    "Logistic Regression": {"classifier__C": [0.01, 0.1, 1, 10]},
    "Decision Tree": {
        "max_depth": [5, 10, 20, None],
        "min_samples_leaf": [1, 5, 20],
    },
    "Random Forest": {
        "n_estimators": [100, 200],
        "max_depth": [10, 20, None],
        "min_samples_leaf": [1, 5],
    },
}


def load_split(path, target=TARGET_COLUMN):
    """Load a processed CSV and return X, y (drops ID if it is present)."""
    frame = pd.read_csv(path)
    if target not in frame.columns:
        raise KeyError(
            f"'{target}' column not found in {path}. "
            f"Columns: {list(frame.columns)[:10]}..."
        )
    y = frame[target]
    X = frame.drop(columns=[target] + (["ID"] if "ID" in frame.columns else []))
    return X, y


def get_models():
    return {
        "Logistic Regression": logistic_model(),
        "Decision Tree": decision_tree_model(),
        "Random Forest": random_forest_model(),
    }


def tune_model(name, X_train, y_train, X_val, y_val, max_trials=8):
    """Try a few hyperparameter settings; score on the validation set.

    Returns (best_fitted_model, results_dataframe).
    """
    from src.evaluation.evaluate_models import compute_metrics

    grid = list(ParameterGrid(PARAM_GRIDS[name]))
    random.Random(42).shuffle(grid)
    rows, best_model, best_score = [], None, -1.0

    for params in grid[:max_trials]:
        model = get_models()[name]
        model.set_params(**params)
        model.fit(X_train, y_train)
        score = compute_metrics(y_val, model.predict(X_val))["Macro F1"]
        rows.append({**params, "Macro F1": score})
        if score > best_score:
            best_model, best_score = model, score

    results = pd.DataFrame(rows).sort_values("Macro F1", ascending=False)
    return best_model, results


def train_and_compare(X_train, y_train, X_validation, y_validation, models=None):
    """Fit every model, evaluate on validation data, save models + metrics."""
    models = models or get_models()
    trained_models, results = {}, []

    os.makedirs("results/metrics", exist_ok=True)
    os.makedirs("results/confusion_matrices", exist_ok=True)

    for name, model in models.items():
        print("\n" + "=" * 50)
        print("Training:", name)
        print("=" * 50)

        start = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start

        metrics, _ = evaluate_model(
            model, X_validation, y_validation, name, split_name="validation"
        )
        metrics = {"Model": name, **metrics, "Training Time (seconds)": training_time}
        results.append(metrics)
        trained_models[name] = model

        # models/<model_name>/<model_name>.pkl
        slug = slugify(name)
        folder = os.path.join("models", slug)
        os.makedirs(folder, exist_ok=True)
        model_path = os.path.join(folder, slug + ".pkl")
        joblib.dump(model, model_path, compress=3)

        print("Accuracy:", round(metrics["Accuracy"], 4))
        print("Macro F1:", round(metrics["Macro F1"], 4))
        print("Training time:", round(training_time, 2), "seconds")
        print("Model saved:", model_path)

    comparison = pd.DataFrame(results).sort_values("Macro F1", ascending=False)
    comparison.to_csv("results/metrics/model_comparison.csv", index=False)
    plot_model_comparison(comparison, "results/plots/model_comparison.png")

    print("\nFINAL MODEL COMPARISON")
    print(comparison.to_string(index=False))
    return trained_models, comparison


def select_best_model(comparison, trained_models, metric="Macro F1"):
    """Return (name, model) with the highest value of `metric`."""
    best_name = comparison.sort_values(metric, ascending=False).iloc[0]["Model"]
    return best_name, trained_models[best_name]


def save_best_model(
    name, model, pipeline_path, output_dir="models/best_model", metric_value=None
):
    """Save best_model.pkl, a copy of the preprocessing pipeline and a small info file."""
    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(model, os.path.join(output_dir, "best_model.pkl"), compress=3)  # compressed: keeps the file under GitHub's 100 MB limit
    shutil.copy(pipeline_path, os.path.join(output_dir, "preprocessing_pipeline.pkl"))

    info = {"best_model": name, "selection_metric": "Macro F1", "validation_macro_f1": metric_value}
    with open(os.path.join(output_dir, "best_model_info.json"), "w") as handle:
        json.dump(info, handle, indent=2)
    print("Best model saved:", name, "->", output_dir)
