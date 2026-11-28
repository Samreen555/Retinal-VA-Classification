"""Glue between the GUI form, validation and the trained model."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gui.validation import validate_inputs  # noqa: E402
from src.predict import VAPredictor  # noqa: E402

CLASS_DESCRIPTIONS = {
    "0-35": "Lowest visual acuity group",
    "36-52": "Low-to-moderate visual acuity group",
    "53-69": "Moderate-to-good visual acuity group",
    "ge70": "Highest visual acuity group",
}

_predictor = None


def get_predictor() -> VAPredictor:
    """Load the model once and reuse it."""
    global _predictor
    if _predictor is None:
        _predictor = VAPredictor()
    return _predictor


def predict_from_form(raw_values: dict) -> dict:
    """Validate raw form values and return a prediction or error messages.

    Returns {"ok": False, "errors": [...]} or
            {"ok": True, "label": str, "description": str,
             "probabilities": dict | None}
    """
    validation = validate_inputs(raw_values)
    if not validation.ok:
        return {"ok": False, "errors": validation.errors}

    try:
        output = get_predictor().predict(validation.cleaned)
    except FileNotFoundError as error:
        return {"ok": False, "errors": [str(error)]}
    except Exception as error:  # keep the GUI alive on unexpected failures
        return {"ok": False, "errors": [f"Prediction failed: {error}"]}

    label = output["label"]
    return {
        "ok": True,
        "label": label,
        "description": CLASS_DESCRIPTIONS.get(label, ""),
        "probabilities": output["probabilities"],
    }
