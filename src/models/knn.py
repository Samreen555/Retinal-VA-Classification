"""K-Nearest Neighbors candidate (distance-based, so features are scaled first)."""
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.models.common import make_scaling


def create_model():
    return Pipeline([
        ("preprocess", make_scaling()),
        ("classifier", KNeighborsClassifier(n_neighbors=31, weights="uniform", n_jobs=-1)),
    ])
