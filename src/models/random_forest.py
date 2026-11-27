"""Optimized Random Forest candidate with tuned depth and estimators."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline


def create_model():
    return Pipeline([
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            max_depth=20,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ])