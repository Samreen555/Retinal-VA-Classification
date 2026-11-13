"""Load the saved best model + preprocessing pipeline and predict grouped_VA.

Expected artifacts (created in notebook 05 / model_comparison.save_best_model):
    models/best_model/best_model.pkl
    models/best_model/preprocessing_pipeline.pkl

The preprocessing pipeline must accept a raw feature row with the columns in
FEATURE_COLUMNS (the same columns as X in 01_EDA.ipynb, after dropping ID and
grouped_VA and adding retinal_measurements_missing).
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BEST_MODEL_DIR = PROJECT_ROOT / "models" / "best_model"
MODEL_PATH = BEST_MODEL_DIR / "best_model.pkl"
PIPELINE_PATH = BEST_MODEL_DIR / "preprocessing_pipeline.pkl"

FEATURE_COLUMNS = [
    "DaysSinceBaseline",
    "Eye",
    "FirstTreatedEye",
    "Gender",
    "Neurosensory",
    "RPE",
    "IRF",
    "SRF",
    "SHRM",
    "Drusenoid_PED",
    "Serous_PED",
    "Fibrovascular_PED",
    "grouped_ethnicity",
    "grouped_age",
    "retinal_measurements_missing",
]


class VAPredictor:
    """Wraps the preprocessing pipeline and the trained classifier."""

    def __init__(self, model_path=MODEL_PATH, pipeline_path=PIPELINE_PATH):
        for path in (model_path, pipeline_path):
            if not Path(path).exists():
                raise FileNotFoundError(
                    f"Required file not found: {path}\n"
                    "Train the models and save the best model first "
                    "(notebooks 04 and 05)."
                )
        self.model = joblib.load(model_path)
        self.pipeline = joblib.load(pipeline_path)

    def _transform(self, row: pd.DataFrame):
        transformed = self.pipeline.transform(row)

        # GaussianNB and some other models need dense input
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()

        if not isinstance(transformed, pd.DataFrame):
            try:
                names = self.pipeline.get_feature_names_out()
                transformed = pd.DataFrame(transformed, columns=names)
            except Exception:
                pass

        # If the model was trained on named columns that differ from the
        # pipeline's output names, fall back to positional input.
        expected = getattr(self.model, "feature_names_in_", None)
        if (
            expected is not None
            and isinstance(transformed, pd.DataFrame)
            and list(transformed.columns) != list(expected)
            and transformed.shape[1] == len(expected)
        ):
            transformed = transformed.to_numpy()
        return transformed

    def predict(self, features: dict) -> dict:
        """Predict from a dict of cleaned features (see gui.validation)."""
        missing = [c for c in FEATURE_COLUMNS if c not in features]
        if missing:
            raise ValueError(f"Missing features: {missing}")

        row = pd.DataFrame(
            [{column: features[column] for column in FEATURE_COLUMNS}],
            columns=FEATURE_COLUMNS,
        )
        data = self._transform(row)

        label = str(self.model.predict(data)[0])

        probabilities = None
        if hasattr(self.model, "predict_proba"):
            try:
                values = self.model.predict_proba(data)[0]
                probabilities = {
                    str(cls): float(p) for cls, p in zip(self.model.classes_, values)
                }
            except Exception:
                probabilities = None

        return {"label": label, "probabilities": probabilities}


if __name__ == "__main__":
    example = {
        "DaysSinceBaseline": 0, "Eye": "Left", "FirstTreatedEye": "Left",
        "Gender": "Female", "Neurosensory": 1.0, "RPE": 1.0, "IRF": 0.0,
        "SRF": 0.0, "SHRM": 0.0, "Drusenoid_PED": 0.0, "Serous_PED": 0.0,
        "Fibrovascular_PED": 0.0, "grouped_ethnicity": "White",
        "grouped_age": "ge80", "retinal_measurements_missing": 0,
    }
    print(VAPredictor().predict(example))
