"""Group-aware model tuning, validation comparison, and best-model selection.

Run from the project root:
    python -m src.evaluation.model_comparison                 # baseline + tune + compare + save best
    python -m src.evaluation.model_comparison --no-tune       # baseline only (default settings)
    python -m src.evaluation.model_comparison --max-trials 2  # quick smoke test

Patient IDs are kept in data/processed/Train.csv ONLY to build GroupKFold folds.
They are removed from X before fitting. Tuning uses the training set only; the
validation set is used for model comparison; the test set is never touched here.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, GroupKFold, ParameterGrid, RandomizedSearchCV

from src.evaluation.evaluate_models import evaluate_model, plot_model_comparison, slugify
from src.models.decision_tree import create_model as decision_tree_model
from src.models.knn import create_model as knn_model
from src.models.logistic_regression import create_model as logistic_model
from src.models.naive_bayes import create_model as naive_bayes_model
from src.models.random_forest import create_model as random_forest_model
from src.models.svm import create_model as svm_model

TARGET_COLUMN = "grouped_VA"
ID_COLUMN = "ID"

# Every key is prefixed with the pipeline step name ("classifier__" / "kernel__").
PARAM_GRIDS = {
    "Logistic Regression": {"classifier__C": [0.01, 0.1, 1, 10]},
    "Naive Bayes": {"classifier__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-2, 1e-1]},
    "KNN": {
        "classifier__n_neighbors": [15, 31, 51, 75, 101],
        "classifier__weights": ["uniform", "distance"],
    },
    "SVM": {
        "classifier__C": [0.1, 1, 3],
        "kernel__gamma": [0.02, 0.05, 0.1],
    },
    "Decision Tree": {
        "classifier__max_depth": [4, 6, 8, 10, 14, 18, 24, None],
        "classifier__min_samples_split": [2, 10, 25, 50],
        "classifier__min_samples_leaf": [5, 10, 20, 40, 80],
        "classifier__max_features": [None, "sqrt", 0.7],
    },
    "Random Forest": {
        "classifier__n_estimators": [150, 250, 350],
        "classifier__max_depth": [10, 15, 20, 30, None],
        "classifier__min_samples_split": [2, 10, 20],
        "classifier__min_samples_leaf": [2, 5, 10, 20],
        "classifier__max_features": ["sqrt", 0.7, 1.0],
        "classifier__class_weight": ["balanced", "balanced_subsample"],
    },
}

REGENERATE_HINT = (
    "Re-run `python -m src.preprocessing.make_splits` to recreate "
    "data/processed/Train.csv, validation.csv and test.csv (with the ID column)."
)


# ------------------------------------------------------------------ data loading
def _read_processed(path, **kwargs):
    try:
        return pd.read_csv(path, **kwargs)
    except pd.errors.EmptyDataError:
        raise ValueError(f"{path} is empty. {REGENERATE_HINT}") from None
    except FileNotFoundError:
        raise FileNotFoundError(f"{path} not found. {REGENERATE_HINT}") from None


def load_split(path, target=TARGET_COLUMN):
    """Return X (without ID and target) and y from a processed CSV."""
    frame = _read_processed(path)
    if target not in frame.columns:
        raise KeyError(f"'{target}' not found in {path}. {REGENERATE_HINT}")
    drop_cols = [target] + ([ID_COLUMN] if ID_COLUMN in frame.columns else [])
    return frame.drop(columns=drop_cols), frame[target].copy()


def load_groups(path):
    """Patient IDs (used only to group CV folds, never as a feature)."""
    try:
        frame = _read_processed(path, usecols=[ID_COLUMN])
    except ValueError as error:
        if "Usecols" in str(error):
            raise ValueError(f"{path} has no '{ID_COLUMN}' column. {REGENERATE_HINT}") from None
        raise
    return frame[ID_COLUMN]


# ------------------------------------------------------------------ models
def get_models():
    """All six syllabus models."""
    return {
        "Logistic Regression": logistic_model(),
        "Naive Bayes": naive_bayes_model(),
        "KNN": knn_model(),
        "Decision Tree": decision_tree_model(),
        "Random Forest": random_forest_model(),
        "SVM": svm_model(),
    }


def tune_model(name, X_train, y_train, groups, max_trials=6, n_splits=3):
    """Tune one model with patient-grouped CV (GroupKFold) on the training set only.

    Scoring is macro F1. Small grids are searched exhaustively; large grids are
    randomly sampled (max_trials candidates). Returns (best_model_refit_on_all_train,
    results_dataframe).
    """
    if groups is None or len(groups) != len(X_train):
        raise ValueError("Patient IDs are required for grouped CV. " + REGENERATE_HINT)

    grid = PARAM_GRIDS[name]
    cv = GroupKFold(n_splits=n_splits)
    common = dict(estimator=get_models()[name], scoring="f1_macro", cv=cv,
                  n_jobs=-1, refit=True, verbose=0)

    if len(ParameterGrid(grid)) <= max_trials:
        search = GridSearchCV(param_grid=grid, **common)
    else:
        search = RandomizedSearchCV(param_distributions=grid, n_iter=max_trials,
                                    random_state=42, **common)

    search.fit(X_train, y_train, groups=pd.Series(groups).to_numpy())

    cv_res = search.cv_results_
    results = pd.DataFrame(cv_res["params"])
    results["CV Macro F1"] = cv_res["mean_test_score"]
    results["CV Std"] = cv_res["std_test_score"]
    results = results.sort_values("CV Macro F1", ascending=False).reset_index(drop=True)
    print(f"{name}: best CV Macro F1={search.best_score_:.4f} | {search.best_params_}")
    return search.best_estimator_, results


# ------------------------------------------------------------------ train / compare / select / save
def train_and_compare(X_train, y_train, X_validation, y_validation, models=None):
    models = models or get_models()
    trained_models, results = {}, []
    os.makedirs("results/metrics", exist_ok=True)
    os.makedirs("results/confusion_matrices", exist_ok=True)
    os.makedirs("results/plots", exist_ok=True)

    for name, model in models.items():
        print("\nTraining:", name)
        start = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - start
        metrics, _ = evaluate_model(model, X_validation, y_validation, name, split_name="validation")
        results.append({"Model": name, **metrics, "Training Time (seconds)": elapsed})
        trained_models[name] = model

        slug = slugify(name)
        folder = os.path.join("models", slug)
        os.makedirs(folder, exist_ok=True)
        joblib.dump(model, os.path.join(folder, slug + ".pkl"), compress=3)
        print(f"Accuracy={metrics['Accuracy']:.4f} | Balanced Acc={metrics['Balanced Accuracy']:.4f} "
              f"| Macro F1={metrics['Macro F1']:.4f} | {elapsed:.1f}s")

    comparison = pd.DataFrame(results).sort_values("Macro F1", ascending=False)
    comparison.to_csv("results/metrics/model_comparison.csv", index=False)
    plot_model_comparison(comparison, "results/plots/model_comparison.png")
    return trained_models, comparison


def select_best_model(comparison, trained_models, metric="Macro F1"):
    best_name = comparison.sort_values(metric, ascending=False).iloc[0]["Model"]
    return best_name, trained_models[best_name]


def save_best_model(name, model, pipeline_path, output_dir="models/best_model",
                    metric_value=None, metric_name="Macro F1"):
    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(model, os.path.join(output_dir, "best_model.pkl"), compress=3)
    shutil.copy(pipeline_path, os.path.join(output_dir, "preprocessing_pipeline.pkl"))
    info = {"best_model": name, "selection_metric": metric_name, "validation_score": metric_value}
    with open(os.path.join(output_dir, "best_model_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print("Saved best model:", name)


# ------------------------------------------------------------------ orchestrator
def main(tune=True, max_trials=6, n_splits=3,
         train_path="data/processed/Train.csv",
         validation_path="data/processed/validation.csv",
         pipeline_path="models/preprocessing_pipeline.pkl"):
    X_train, y_train = load_split(train_path)
    X_val, y_val = load_split(validation_path)

    # 1) baseline with default settings -> model_comparison_default.csv (used by notebook 05)
    trained_models, comparison = train_and_compare(X_train, y_train, X_val, y_val, get_models())
    comparison.to_csv("results/metrics/model_comparison_default.csv", index=False)

    # 2) grouped-CV tuning on the TRAIN set only, then re-compare on validation
    if tune:
        groups = load_groups(train_path)
        tuned, frames = {}, []
        for name in get_models():
            print(f"\nTuning: {name}")
            best, results = tune_model(name, X_train, y_train, groups, max_trials, n_splits)
            tuned[name] = best
            frames.append(results.assign(Model=name))
        pd.concat(frames, ignore_index=True).to_csv(
            "results/metrics/grouped_cv_tuning_results.csv", index=False)
        trained_models, comparison = train_and_compare(X_train, y_train, X_val, y_val, tuned)

    # 3) select by validation Macro F1 and save (the test set is not touched here)
    best_name, best_model = select_best_model(comparison, trained_models, metric="Macro F1")
    best_score = float(comparison.set_index("Model").loc[best_name, "Macro F1"])
    print(f"\nBest model: {best_name} | validation Macro F1 = {best_score:.4f}")
    save_best_model(best_name, best_model, pipeline_path, metric_value=best_score)
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-tune", action="store_true", help="skip tuning, use default settings")
    parser.add_argument("--max-trials", type=int, default=6)
    parser.add_argument("--n-splits", type=int, default=3)
    args = parser.parse_args()
    main(tune=not args.no_tune, max_trials=args.max_trials, n_splits=args.n_splits)