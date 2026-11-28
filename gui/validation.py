"""Input validation for the Retinal VA prediction GUI.

The GUI sends every field as raw text. This module checks the values,
converts them to the right types and builds the derived feature
``retinal_measurements_missing`` (1 when all eight retinal measurements are
left blank, exactly as in the preprocessing notebook).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# Allowed values come from the value counts in 01_EDA.ipynb
CATEGORICAL_OPTIONS = {
    "Eye": ["Left", "Right"],
    "FirstTreatedEye": ["Left", "Right", "Both"],
    "Gender": ["Female", "Male"],
    "grouped_ethnicity": ["White", "Asian", "Black", "Other or unknown"],
    "grouped_age": ["50-59", "60-69", "70-79", "ge80"],
}

RETINAL_FEATURES = [
    "Neurosensory",
    "RPE",
    "IRF",
    "SRF",
    "SHRM",
    "Drusenoid_PED",
    "Serous_PED",
    "Fibrovascular_PED",
]

DAYS_MIN, DAYS_MAX = -3650, 7300   # days relative to baseline visit
RETINAL_MIN, RETINAL_MAX = 0.0, 2e7  # 20,000,000: above the largest raw value (about 16.7M)


@dataclass
class ValidationResult:
    cleaned: dict = field(default_factory=dict)
    errors: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _is_blank(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return False


def _to_float(value):
    number = float(str(value).strip())
    if math.isnan(number) or math.isinf(number):
        raise ValueError("not a finite number")
    return number


def validate_inputs(raw: dict) -> ValidationResult:
    """Validate raw GUI values and return cleaned model-ready values."""
    result = ValidationResult()
    cleaned = result.cleaned
    errors = result.errors

    # --- categorical fields -------------------------------------------------
    for name, options in CATEGORICAL_OPTIONS.items():
        value = raw.get(name)
        if _is_blank(value):
            errors.append(f"{name}: please select a value.")
        elif str(value).strip() not in options:
            errors.append(f"{name}: '{value}' is not valid. Choose one of {options}.")
        else:
            cleaned[name] = str(value).strip()

    # --- days since baseline ------------------------------------------------
    days_raw = raw.get("DaysSinceBaseline")
    if _is_blank(days_raw):
        errors.append("DaysSinceBaseline: please enter a whole number of days.")
    else:
        try:
            days = _to_float(days_raw)
            if not days.is_integer():
                raise ValueError("not a whole number")
            days = int(days)
            if not DAYS_MIN <= days <= DAYS_MAX:
                errors.append(
                    f"DaysSinceBaseline: must be between {DAYS_MIN} and {DAYS_MAX}."
                )
            else:
                cleaned["DaysSinceBaseline"] = days
        except ValueError:
            errors.append("DaysSinceBaseline: must be a whole number (e.g. 0, 90, -56).")

    # --- retinal measurements ----------------------------------------------
    blanks = [f for f in RETINAL_FEATURES if _is_blank(raw.get(f))]

    if 0 < len(blanks) < len(RETINAL_FEATURES):
        errors.append(
            "Retinal measurements: enter all 8 values, or leave all 8 blank if no "
            "scan is available. Missing: " + ", ".join(blanks)
        )

    for feature in RETINAL_FEATURES:
        value = raw.get(feature)
        if _is_blank(value):
            cleaned[feature] = float("nan")
            continue
        try:
            number = _to_float(value)
        except ValueError:
            errors.append(f"{feature}: must be a number.")
            continue
        if number < RETINAL_MIN:
            errors.append(f"{feature}: cannot be below {RETINAL_MIN}.")
        elif RETINAL_MAX is not None and number > RETINAL_MAX:
            errors.append(f"{feature}: cannot be above {RETINAL_MAX}.")
        else:
            cleaned[feature] = number

    cleaned["retinal_measurements_missing"] = int(len(blanks) == len(RETINAL_FEATURES))
    return result