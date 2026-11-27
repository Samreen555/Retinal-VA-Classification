"""Shared feature scaling used by the distance- and margin-based models."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from src.preprocessing.preprocessing import LONGITUDINAL_COLUMNS
SCALE_ONLY_COLUMNS = ["DaysSinceBaseline", "Neurosensory", "RPE"] + LONGITUDINAL_COLUMNS

# Right-skewed retinal measurements: log1p first, then standardise
SKEWED_COLUMNS = ["IRF", "SRF", "SHRM", "Drusenoid_PED", "Serous_PED", "Fibrovascular_PED"]
# Other continuous features: standardise only
SCALE_ONLY_COLUMNS = ["DaysSinceBaseline", "Neurosensory", "RPE"]


def make_scaling():
    """Log-transform and scale the continuous features; pass binary/one-hot/ordinal columns through."""
    return ColumnTransformer(
        transformers=[
            ("log_scale", Pipeline([
                ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                ("scale", StandardScaler()),
            ]), SKEWED_COLUMNS),
            ("scale", StandardScaler(), SCALE_ONLY_COLUMNS),
        ],
        remainder="passthrough",
    )
