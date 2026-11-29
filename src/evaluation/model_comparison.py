"""Group-aware model tuning and validation comparison.
IDs are retained in processed CSVs solely for CV grouping and are removed from X.

Checkpointing:
    * Every trained model is saved to models/<slug>/<slug>.pkl together with a small
      metadata file models/<slug>/<slug>_meta.json (training time, sklearn version,
      timestamp, feature columns, number of training rows).
    * train_and_compare() reuses an existing checkpoint instead of retraining, unless
      force_retrain=True, the checkpoint's feature columns do not match X_train, or
      explicit (e.g. tuned) models are passed in.
    * cross_validate_models() reports mean +/- std of accuracy, balanced accuracy and macro F1
      over patient-grouped folds for any set of models and saves them to
      results/metrics/cross_validation_results.csv.
    * tune_model() saves its CV results to results/metrics/grouped_cv_tuning_results.csv
      (one block of rows per model, replaced when that model is tuned again).
"""
from __future__ import annotations
import json, os, shutil, time
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterSampler, StratifiedGroupKFold, cross_validate
from src.evaluation.evaluate_models import evaluate_model, plot_model_comparison, slugify
from src.models.decision_tree import create_model as decision_tree_model
from src.models.knn import create_model as knn_model
from src.models.naive_bayes import create_model as naive_bayes_model
from src.models.random_forest import create_model as random_forest_model
from src.models.svm import create_model as svm_model

TARGET_COLUMN = "grouped_VA"
ID_COLUMN = "ID"
TUNING_RESULTS_PATH = "results/metrics/grouped_cv_tuning_results.csv"
CV_RESULTS_PATH = "results/metrics/cross_validation_results.csv"
PARAM_DISTRIBUTIONS = {
    "Naive Bayes": {"classifier__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-2, 1e-1]},
    "KNN": {
        "classifier__n_neighbors": [15, 31, 51, 75, 101],
        "classifier__weights": ["uniform", "distance"],
    },
    "SVM": {
        "classifier__C": [0.1, 1, 3],
        "kernel__gamma": [0.02, 0.05, 0.1],
    },
    # every model is a Pipeline whose last step is named "classifier",
    # so its parameters need the "classifier__" prefix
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
    "Re-run `python -m src.preprocessing.make_splits` (with the revised preprocessing.py) "
    "to recreate data/processed/Train.csv, validation.csv and test.csv."
)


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
    y = frame[target].copy()
    drop_cols = [target] + ([ID_COLUMN] if ID_COLUMN in frame.columns else [])
    X = frame.drop(columns=drop_cols)
    return X, y


def load_groups(path):
    """Patient IDs used only to group cross-validation folds (never as features)."""
    try:
        frame = _read_processed(path, usecols=[ID_COLUMN])
    except ValueError as error:
        if "Usecols" in str(error):
            raise ValueError(f"{path} has no '{ID_COLUMN}' column. {REGENERATE_HINT}") from None
        raise
    return frame[ID_COLUMN]


def get_models():
    return {
        "Naive Bayes": naive_bayes_model(),
        "KNN": knn_model(),
        "Decision Tree": decision_tree_model(),
        "Random Forest": random_forest_model(),
        "SVM": svm_model(),
    }


# ---------------------------------------------------------------- checkpoints
def _checkpoint_paths(name):
    slug = slugify(name)
    folder = os.path.join("models", slug)
    return folder, os.path.join(folder, slug + ".pkl"), os.path.join(folder, slug + "_meta.json")


def save_checkpoint(name, model, elapsed, X_train):
    """Save the fitted model plus a small metadata file next to it."""
    folder, model_path, meta_path = _checkpoint_paths(name)
    os.makedirs(folder, exist_ok=True)
    joblib.dump(model, model_path, compress=3)
    meta = {
        "model": name,
        "training_time_seconds": elapsed,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "n_train_rows": int(len(X_train)),
        "feature_columns": list(X_train.columns),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return model_path


def load_checkpoint(name, X_train):
    """Return (model, elapsed_seconds) if a valid checkpoint exists, else None.

    A checkpoint is rejected (so the model is retrained) when the feature columns
    or the sklearn version differ from the current run.
    """
    _, model_path, meta_path = _checkpoint_paths(name)
    if not (os.path.exists(model_path) and os.path.exists(meta_path)):
        return None
    try:
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("feature_columns") != list(X_train.columns):
            print(f"{name}: checkpoint features differ from current data - retraining.")
            return None
        if meta.get("sklearn_version") != sklearn.__version__:
            print(f"{name}: checkpoint made with sklearn {meta.get('sklearn_version')} - retraining.")
            return None
        model = joblib.load(model_path)
        return model, float(meta.get("training_time_seconds", float("nan")))
    except Exception as error:  # corrupt / unreadable checkpoint -> retrain
        print(f"{name}: could not load checkpoint ({error}) - retraining.")
        return None


# ---------------------------------------------------------------- tuning
def _save_tuning_results(name, results, path=TUNING_RESULTS_PATH):
    """Write this model's CV results into one shared CSV (replacing its old rows)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new_rows = results.copy()
    new_rows.insert(0, "Model", name)
    if os.path.exists(path):
        try:
            old = pd.read_csv(path)
            old = old[old["Model"] != name]
            new_rows = pd.concat([old, new_rows], ignore_index=True)
        except (pd.errors.EmptyDataError, KeyError):
            pass
    new_rows.to_csv(path, index=False)


def tune_model(name, X_train, y_train, groups, max_trials=6, n_splits=3, save_results=True):
    """Select parameters using patient-grouped, stratified CV inside training only.

    The CV results are saved to results/metrics/grouped_cv_tuning_results.csv.
    """
    if groups is None or len(groups) != len(X_train):
        raise ValueError("Patient IDs are required for leakage-safe grouped CV. Recreate processed splits first.")
    # fail fast (before any slow CV) if a parameter name does not exist on the model
    valid = get_models()[name].get_params()
    invalid = [p for p in PARAM_DISTRIBUTIONS[name] if p not in valid]
    if invalid:
        raise ValueError(
            f"{name}: invalid parameter names {invalid}. "
            f"Pipeline parameters need the step prefix, e.g. 'classifier__max_depth'."
        )
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    candidates = list(ParameterSampler(PARAM_DISTRIBUTIONS[name], n_iter=max_trials, random_state=42))
    rows, best_params, best_score = [], None, -1.0
    for trial, params in enumerate(candidates, start=1):
        fold_scores = []
        for train_idx, val_idx in cv.split(X_train, y_train, groups):
            model = get_models()[name]
            model.set_params(**params)
            model.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
            prediction = model.predict(X_train.iloc[val_idx])
            score = f1_score(y_train.iloc[val_idx], prediction, average="macro", zero_division=0)
            fold_scores.append(score)
        mean_score = float(np.mean(fold_scores))
        rows.append({"Trial": trial, **params, "CV Macro F1": mean_score,
                     "CV Std": float(np.std(fold_scores))})
        if mean_score > best_score:
            best_score, best_params = mean_score, params
        print(f"{name}: trial {trial}/{len(candidates)} | CV Macro F1={mean_score:.4f}")
    best_model = get_models()[name]
    best_model.set_params(**best_params)
    best_model.fit(X_train, y_train)
    results = pd.DataFrame(rows).sort_values("CV Macro F1", ascending=False)
    if save_results:
        _save_tuning_results(name, results)
    return best_model, results


# ---------------------------------------------------------------- cross-validation
def cross_validate_models(models, X, y, groups, n_splits=5, save_path=CV_RESULTS_PATH):
    """Patient-grouped, stratified K-fold cross-validation for several models.

    Use it on the TRAINING data only (the validation and test sets stay untouched).
    Reports mean and std over folds for accuracy, balanced accuracy and macro F1.
    This measures how stable a model is across patient groups; it does not change
    or improve the models.
    """
    if groups is None or len(groups) != len(X):
        raise ValueError("groups must contain one patient ID per row of X (grouped CV needs patient IDs).")
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scoring = {"acc": "accuracy", "bal_acc": "balanced_accuracy", "f1": "f1_macro"}
    rows = []
    for name, model in models.items():
        print(f"Cross-validating: {name} ({n_splits} folds)")
        start = time.time()
        scores = cross_validate(model, X, y, groups=groups, cv=cv, scoring=scoring, n_jobs=1)
        rows.append({
            "Model": name,
            "CV Accuracy": float(np.mean(scores["test_acc"])),
            "CV Accuracy Std": float(np.std(scores["test_acc"])),
            "CV Balanced Accuracy": float(np.mean(scores["test_bal_acc"])),
            "CV Balanced Accuracy Std": float(np.std(scores["test_bal_acc"])),
            "CV Macro F1": float(np.mean(scores["test_f1"])),
            "CV Macro F1 Std": float(np.std(scores["test_f1"])),
            "Folds": n_splits,
            "Time (seconds)": time.time() - start,
        })
        print(f"  Accuracy={rows[-1]['CV Accuracy']:.4f} +/- {rows[-1]['CV Accuracy Std']:.4f} | "
              f"Macro F1={rows[-1]['CV Macro F1']:.4f} +/- {rows[-1]['CV Macro F1 Std']:.4f}")
    results = pd.DataFrame(rows).sort_values("CV Macro F1", ascending=False).reset_index(drop=True)
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        results.to_csv(save_path, index=False)
    return results


# ---------------------------------------------------------------- comparison
def train_and_compare(X_train, y_train, X_validation, y_validation, models=None, force_retrain=False):
    """Train (or reload) every model, evaluate on validation and save the comparison.

    Checkpoint rules:
        * default models (models=None): reuse models/<slug>/<slug>.pkl when it exists
          and matches the data, so a crash at the last model does not lose the others.
        * explicit models (e.g. tuned_models): always retrained and the checkpoint is
          overwritten, so an old default-settings checkpoint is never used by mistake.
        * force_retrain=True: retrain everything.
    """
    force_retrain = force_retrain or models is not None
    models = models or get_models()
    trained_models, results = {}, []
    os.makedirs("results/metrics", exist_ok=True)
    os.makedirs("results/confusion_matrices", exist_ok=True)
    os.makedirs("results/plots", exist_ok=True)
    for name, model in models.items():
        print("\nTraining:", name)
        checkpoint = None if force_retrain else load_checkpoint(name, X_train)
        if checkpoint is not None:
            model, elapsed = checkpoint
            print(f"Loaded checkpoint: {_checkpoint_paths(name)[1]}")
        else:
            start = time.time()
            model.fit(X_train, y_train)
            elapsed = time.time() - start
            save_checkpoint(name, model, elapsed, X_train)  # saved right away, before evaluation
        metrics, _ = evaluate_model(model, X_validation, y_validation, name, split_name="validation")
        results.append({"Model": name, **metrics, "Training Time (seconds)": elapsed})
        trained_models[name] = model
        print(f"Accuracy={metrics['Accuracy']:.4f} | Macro F1={metrics['Macro F1']:.4f} | {elapsed:.1f}s")
    comparison = pd.DataFrame(results).sort_values("Macro F1", ascending=False)
    comparison.to_csv("results/metrics/model_comparison.csv", index=False)
    plot_model_comparison(comparison, "results/plots/model_comparison.png")
    return trained_models, comparison


def select_best_model(comparison, trained_models, metric="Macro F1"):
    best_name = comparison.sort_values(metric, ascending=False).iloc[0]["Model"]
    return best_name, trained_models[best_name]


def save_best_model(name, model, pipeline_path, output_dir="models/best_model", metric_value=None, metric_name="Macro F1"):
    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(model, os.path.join(output_dir, "best_model.pkl"), compress=3)
    shutil.copy(pipeline_path, os.path.join(output_dir, "preprocessing_pipeline.pkl"))
    info = {
        "best_model": name,
        "selection_metric": metric_name,
        "validation_score": metric_value,
        "sklearn_version": sklearn.__version__,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(os.path.join(output_dir, "best_model_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print("Saved best model:", name)