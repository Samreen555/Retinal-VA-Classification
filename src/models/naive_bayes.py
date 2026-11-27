"""Gaussian Naive Bayes candidate (log-transformed and scaled features, variance smoothing)."""
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline

from src.models.common import make_scaling


def create_model():
    return Pipeline([
        ("preprocess", make_scaling()),
        ("classifier", GaussianNB(var_smoothing=1e-3)),
    ])
