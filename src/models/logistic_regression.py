import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from src.preprocessing.preprocessing import LONGITUDINAL_COLUMNS
SCALE_ONLY_COLUMNS = ["DaysSinceBaseline", "Neurosensory", "RPE"] + LONGITUDINAL_COLUMNS

# Highly right-skewed retinal measurements: log1p first, then scale
SKEWED_COLUMNS = ["IRF", "SRF", "SHRM", "Drusenoid_PED", "Serous_PED", "Fibrovascular_PED"]
# Other continuous features: scale only
SCALE_ONLY_COLUMNS = ["DaysSinceBaseline", "Neurosensory", "RPE"]


def create_model():
    """Logistic regression with its own log1p + standardisation step.

    Logistic regression is sensitive to feature scale, so the scaling lives
    inside this model's pipeline and is fitted on the training data only.
    Binary / one-hot / ordinal columns pass through unchanged.
    """
    scaling = ColumnTransformer(
        transformers=[
            ("log_scale", Pipeline([
                ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                ("scale", StandardScaler()),
            ]), SKEWED_COLUMNS),
            ("scale", StandardScaler(), SCALE_ONLY_COLUMNS),
        ],
        remainder="passthrough",
    )

    model = Pipeline([
        ("preprocess", scaling),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        )),
    ])

    return model
