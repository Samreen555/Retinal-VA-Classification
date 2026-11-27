"""Decision Tree candidate (no scaling needed for tree models)."""
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier


def create_model():
    return Pipeline([
        ("classifier", DecisionTreeClassifier(
            random_state=42,
            class_weight="balanced",   # 4-class VA is imbalanced
        )),
    ])