# Data

## Source
`raw/AMD_longitudinal_MEH_v4.csv` is a longitudinal age-related macular degeneration (AMD) dataset.
**Each row is one (patient, visit) pair**, not one patient.

| | Count |
|---|---|
| Raw rows | 169,716 |
| Unique patients (`ID`) | 3,359 |
| Rows with missing target (`grouped_VA`), dropped | 27,975 |
| Rows used for modelling | 141,741 |

Raw columns: `ID`, `DaysSinceBaseline`, `Eye`, `FirstTreatedEye`, `Gender`, `Neurosensory`, `RPE`,
`IRF`, `SRF`, `SHRM`, `Drusenoid_PED`, `Serous_PED`, `Fibrovascular_PED`, `grouped_ethnicity`,
`grouped_age`, `grouped_VA`.

## Target
`grouped_VA`: visual acuity group, 4 classes: `0-35`, `36-52`, `53-69`, `ge70`.
The classes are imbalanced (`ge70` is the largest, `36-52` the smallest), so models use
`class_weight="balanced"` where supported and **Macro F1** is the main selection metric.

## Group key: `ID`
The same patient appears many times (about 42 visits on average). Every split and every
cross-validation fold in this project is **grouped by `ID`**: all visits of a patient stay together.

## Why there is no random row-wise split
Rows from the same patient are highly correlated (same eye, similar scans, similar VA over time).
A random row split would put visits of the same patient in both training and evaluation data, so the
model could recognise patients instead of learning general patterns. The scores would be
over-optimistic (data leakage). The assignment forbids it, and it is not used anywhere in this project.

## Splits (patient-level, `GroupShuffleSplit`, `random_state=42`)

| Split | Share of patients | Patients | Rows | Used for |
|---|---|---|---|---|
| Test | 20% of all patients | 672 | 28,126 | final one-time evaluation only |
| Validation | 12.5% of the remaining patients (about 10% of all) | 336 | 14,096 | model comparison |
| Train | the rest (about 70%) | 2,350 | 99,519 | fitting, preprocessing, and grouped-CV tuning |

- The test set is never used for tuning or model selection.
- Hyperparameters are tuned only on the training set with `GroupKFold` (patient-grouped).
- Class distribution is similar across the splits (proportions):

| Class | Train | Validation | Test |
|---|---|---|---|
| ge70 | 0.470 | 0.448 | 0.443 |
| 53-69 | 0.253 | 0.244 | 0.255 |
| 0-35 | 0.169 | 0.183 | 0.183 |
| 36-52 | 0.108 | 0.125 | 0.119 |

## How the processed files were generated
Run from the project root:

```
python -m src.preprocessing.make_splits       # writes the files below + models/preprocessing_pipeline.pkl
python -m src.preprocessing.data_validation   # checks quality and that patients are disjoint
```

Files in `processed/`:

| File | Content |
|---|---|
| `Train.csv`, `validation.csv`, `test.csv` | Model-ready features + `grouped_VA` + `ID` |
| `split_groups.json` | `{"train": [IDs], "validation": [IDs], "test": [IDs]}` |

Preprocessing (imputers and encoders are **fitted on the training split only**, then applied to
validation and test):
1. Compute the longitudinal features (below) per patient.
2. Drop rows with missing `grouped_VA`.
3. Add `retinal_measurements_missing` (1 when all eight retinal measurements are missing, that is, no scan).
4. Median-impute the numeric columns (retinal values are right-skewed).
5. Most-frequent-impute and ordinal-encode `grouped_age` (`50-59` < `60-69` < `70-79` < `ge80`).
6. One-hot encode `Eye`, `FirstTreatedEye`, `Gender`, `grouped_ethnicity`.

Model-specific scaling (`log1p` on skewed retinal columns, then standardisation) is done inside the
pipelines of the scale-sensitive models (Logistic Regression, KNN, SVM, Naive Bayes), so it is also
fitted on training data only. Tree models are not scaled.

**`ID` in the CSVs is metadata, not a feature.** It is kept only to build patient-grouped CV folds
and is dropped before any model is fitted.

## Longitudinal features
Computed per patient (visits ordered by `DaysSinceBaseline`) in
`add_longitudinal_features()` (`src/preprocessing/preprocessing.py`). They use only the current and
earlier visits of the same patient, never the target and never other patients. Since every patient
belongs to exactly one split, they cause no leakage between splits.

| Column | Meaning |
|---|---|
| `visit_number` | 1, 2, 3, ...: position of the visit in the patient's history |
| `days_since_first_visit` | `DaysSinceBaseline` minus the patient's earliest `DaysSinceBaseline` |
| `change_from_baseline_<col>` | current value minus the patient's first available (non-missing) value; for each of the 8 retinal columns (`Neurosensory`, `RPE`, `IRF`, `SRF`, `SHRM`, `Drusenoid_PED`, `Serous_PED`, `Fibrovascular_PED`) |

Notes:
- The features are computed **before** rows with a missing target are dropped, so `visit_number`
  reflects the real visit history.
- `change_from_baseline_*` is 0 at the first scan and `NaN` (later median-imputed) when the current
  scan is missing.
- Switch: `USE_LONGITUDINAL_FEATURES` in `src/preprocessing/preprocessing.py`. After changing it, re-run
  `make_splits` and retrain all models.
- The GUI asks for visit number, days since first visit and the first-scan values, and builds the same
  features before predicting.