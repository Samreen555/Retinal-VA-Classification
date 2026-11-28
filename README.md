# Retinal VA Classification

Machine Learning Lab group project: predict the Visual Acuity group (`grouped_VA`:
`0-35`, `36-52`, `53-69`, `ge70`) from retinal biomarkers and demographics
(AMD longitudinal dataset).

## Pipeline
1. `notebooks/01_EDA` – EDA, preprocessing; `python -m src.preprocessing.make_splits` creates the patient-level train/validation/test CSVs and the preprocessing pipeline
2. `notebooks/04_Model_Training.ipynb` – train 3 models (Logistic Regression, Decision Tree, Random Forest)
3. `notebooks/05_Model_Comparison.ipynb` – compare on validation set, select best model by macro F1
4. `notebooks/06_Final_Model_Evaluation.ipynb` – single evaluation on the test set
5. `gui/app.py` – GUI that predicts `grouped_VA` from user input

## Setup
```
pip install -r requirements.txt
```

## Run
```
jupyter notebook          # run notebooks 04 -> 05 -> 06
python gui/app.py         # launch the GUI (needs models/best_model/)
pytest tests              # run tests
```
Run all scripts from the project root.

## Important
The split is by patient ID (no row-wise random split) because each patient has many records.
