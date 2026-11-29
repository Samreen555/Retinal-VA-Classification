# Retinal Visual Acuity Classification Using Machine Learning

A Machine Learning Lab project at **Bahria University, Islamabad**, focused on classifying Visual Acuity (VA) groups from retinal biomarkers, demographic information, and visit history in an Age-related Macular Degeneration (AMD) longitudinal dataset.

---

## Project Overview

Age-related Macular Degeneration (AMD) is an eye condition that affects central vision. Visual Acuity (VA) is an important measure of how clearly a person can see.

This project develops a multiclass machine learning system to classify patient visits into four Visual Acuity categories using retinal biomarkers and patient-related information.

The project uses five instructor-approved machine learning algorithms and compares their performance using classification metrics, with **Macro F1-score as the primary model-selection metric**.

> **Disclaimer:** This is an academic machine learning project. Its predictions are intended for educational and research purposes only and are not validated for clinical diagnosis or treatment decisions.

---

## Project Objectives

- Explore and understand the AMD longitudinal dataset.
- Analyze target-class distribution and missing values.
- Develop a reproducible data preprocessing pipeline.
- Prevent data leakage through patient-level data splitting.
- Implement and compare five machine learning classification algorithms.
- Select the best-performing model using validation Macro F1-score.
- Develop a Tkinter-based graphical user interface (GUI) for VA prediction.

---

## Dataset Description

**Dataset:** `AMD_longitudinal_MEH_v4.csv`

The dataset contains longitudinal observations, meaning that individual patients may have multiple visit records.

| Dataset Information | Value |
|---|---:|
| Total records | 169,716 |
| Unique patients | 3,359 |
| Total columns | 16 |
| Target variable | `grouped_VA` |
| Number of target classes | 4 |

### Target Classes

The target variable `grouped_VA` represents four Visual Acuity categories:

| Class | VA Range | Description |
|---|---|---|
| 0–35 | 0–35 ETDRS letters | Very Low VA |
| 36–52 | 36–52 ETDRS letters | Low VA |
| 53–69 | 53–69 ETDRS letters | Moderate VA |
| ge70 | 70 or more ETDRS letters | High VA |

### Feature Categories

The dataset contains the following types of information:

**Patient and Demographic Information**
- `ID`
- `Eye`
- `FirstTreatedEye`
- `Gender`
- `grouped_ethnicity`
- `grouped_age`

**Retinal Biomarkers**
- `Neurosensory`
- `RPE`
- `IRF`
- `SRF`
- `SHRM`
- `Drusenoid_PED`
- `Serous_PED`
- `Fibrovascular_PED`

**Visit Information**
- `DaysSinceBaseline`

**Target**
- `grouped_VA`

### Class Distribution

The labelled records have the following approximate class distribution:

| VA Class | Percentage |
|---|---:|
| 0–35 | 17.3% |
| 36–52 | 11.2% |
| 53–69 | 25.3% |
| ge70 | 46.2% |

The dataset is imbalanced, with the `ge70` class representing the largest proportion and `36–52` representing the smallest proportion. Therefore, Macro F1-score is used as the primary evaluation metric.

---

## Machine Learning Algorithms

The project implements and compares five multiclass classification algorithms:

| Algorithm | Description |
|---|---|
| Decision Tree | Classifies observations using decision rules. |
| Random Forest | Combines multiple decision trees to improve predictive performance. |
| K-Nearest Neighbors (KNN) | Predicts a class based on the nearest training observations. |
| Gaussian Naive Bayes | Uses probability distributions and Bayes' theorem for classification. |
| Support Vector Machine (SVM) | Finds decision boundaries to separate observations into classes. |

**Note:** Logistic Regression is excluded according to the instructor's instructions.

---

## Methodology

The project follows these main stages:

1. **Dataset Understanding:** Inspect dataset dimensions, columns, data types, target variable, and patient records.
2. **Exploratory Data Analysis:** Examine class distribution, missing values, and important dataset characteristics.
3. **Data Preprocessing:** Handle missing values and encode categorical and ordinal features.
4. **Patient-Level Splitting:** Separate training, validation, and test data using patient IDs as grouping information.
5. **Model Training:** Train the five approved classification algorithms.
6. **Model Comparison:** Evaluate models using consistent classification metrics.
7. **Best Model Selection:** Select the model with the highest validation Macro F1-score.
8. **GUI Development:** Integrate the saved model into a Tkinter prediction interface.

### Data Preprocessing

The preprocessing workflow includes:

- Removing records with missing target labels.
- Applying median imputation to numerical retinal biomarkers.
- Applying one-hot encoding to nominal categorical features.
- Applying ordinal encoding to age categories, using the defined age order.
- Applying scaling where required by the selected model.
- Removing `ID` from model input features while retaining it for patient-level grouping.

### Patient-Level Data Splitting

Since each patient may have multiple visits, a normal random row-level split could place records from the same patient in both training and testing datasets.

This would cause data leakage and potentially produce misleading evaluation results.

To prevent this, the project uses `GroupShuffleSplit` with patient IDs as grouping information.

The intended split proportions are:

| Dataset | Proportion |
|---|---:|
| Training | 70% |
| Validation | 10% |
| Testing | 20% |

All visits belonging to an individual patient remain within the same partition.

---

## Model Evaluation

The models are evaluated using the following metrics:

- **Accuracy:** Overall proportion of correct predictions.
- **Precision (Macro):** Average precision across all classes.
- **Recall (Macro):** Average recall across all classes.
- **Macro F1-score:** Average F1-score across all classes, treating each class equally.
- **Weighted F1-score:** F1-score weighted according to class frequency.
- **Confusion Matrix:** Shows correct and incorrect predictions for each class.

**Primary selection metric:** Validation Macro F1-score.

**Secondary metric:** Validation Accuracy.

The final test set is reserved for evaluating the selected model's generalization performance.

---

## Project Structure

```text
Retinal-VA-Classification/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── README.md
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Data_Preprocessing.ipynb
│   ├── 03_Data_Splitting.ipynb
│   ├── 04_Model_Training.ipynb
│   ├── 05_Model_Comparison.ipynb
│   └── 06_Final_Model_Evaluation.ipynb
│
├── src/
│   ├── preprocessing/
│   │   ├── preprocessing.py
│   │   ├── data_validation.py
│   │   └── make_splits.py
│   │
│   ├── models/
│   │   ├── common.py
│   │   ├── decision_tree.py
│   │   ├── random_forest.py
│   │   ├── knn.py
│   │   ├── naive_bayes.py
│   │   └── svm.py
│   │
│   ├── evaluation/
│   │   ├── model_comparison.py
│   │   ├── evaluate_models.py
│   │   ├── metrics.py
│   │   └── visualization.py
│   │
│   └── predict.py
│
├── models/
│   ├── preprocessing_pipeline.pkl
│   └── best_model/
│       └── best_model.pkl
│
├── results/
│   ├── metrics/
│   ├── confusion_matrices/
│   └── plots/
│
├── gui/
│   ├── app.py
│   ├── prediction.py
│   └── validation.py
│
├── tests/
│
├── report/
│
├── docs/
│
├── .gitignore
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Samreen555/Retinal-VA-Classification.git
```

### 2. Navigate to the Project Directory

```bash
cd Retinal-VA-Classification
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Project

### Step 1: Explore the Dataset

Open the notebooks in the following order:

1. `01_EDA.ipynb`
2. `02_Data_Preprocessing.ipynb`
3. `03_Data_Splitting.ipynb`
4. `04_Model_Training.ipynb`
5. `05_Model_Comparison.ipynb`
6. `06_Final_Model_Evaluation.ipynb`

### Step 2: Generate Processed Data

Run the preprocessing and data-splitting workflow using the project scripts or the corresponding notebooks.

### Step 3: Train and Compare Models

Run the model-training and comparison workflow to train the five classification algorithms and generate evaluation results.

### Step 4: Run the GUI

After the required model and preprocessing files have been generated, launch the Tkinter application:

```bash
python -m gui.app
```

The GUI provides an interface for entering patient and retinal feature information and displaying the predicted Visual Acuity class.

> The GUI requires the saved model and preprocessing artifacts at the paths expected by the application.

---

## Results and Outputs

The project stores evaluation results and visualizations in the `results/` directory.

| Directory | Contents |
|---|---|
| `results/metrics/` | Model comparison and classification reports |
| `results/confusion_matrices/` | Confusion matrix images for the five models |
| `results/plots/` | EDA charts, missing-value plots, model comparison charts, and feature importance plots |

The selected model and preprocessing pipeline are stored in the `models/` directory.

Final performance values should be taken from the generated evaluation files rather than estimated or manually entered.

---

## Graphical User Interface

The project includes a desktop prediction interface developed using Python Tkinter.

The interface is intended to:

- Accept patient and retinal biomarker information.
- Validate user inputs.
- Apply the saved preprocessing pipeline.
- Generate a prediction using the selected classification model.
- Display the predicted Visual Acuity category.

The application is intended for educational demonstration and research purposes.

---

## Technologies Used

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn
- **Data Processing:** Pandas, NumPy
- **Data Visualization:** Matplotlib
- **GUI Development:** Tkinter
- **Model Serialization:** Joblib
- **Development Environment:** Jupyter Notebook, Visual Studio Code
- **Version Control:** Git and GitHub

---

## Team Members

**Samreen Farhat**  
Registration No: `01-131232-079`

Responsibilities:
- Five machine learning model implementations
- Model training
- Model comparison
- Model evaluation
- Best model selection
- GUI development
- Prediction integration
- GitHub repository organization
- Project report
- Collaboration and coordination

**Umama Hidayat Khan**  
Registration No: `01-131232-107`

Responsibilities:
- Dataset understanding
- Exploratory Data Analysis (EDA)
- Missing-value analysis
- Data preprocessing
- Patient-level splitting

**Shared Responsibility:**
- Presentation preparation and delivery

---

## Future Improvements

- Improve minority-class classification performance.
- Investigate suitable class-imbalance handling techniques.
- Explore additional feature-selection and hyperparameter-tuning strategies.
- Evaluate the system on an independent external dataset.
- Investigate temporal modelling approaches for longitudinal patient visits.
- Improve GUI usability and prediction reporting.

---

## Academic Information

**University:** Bahria University, Islamabad  
**Department:** Software Engineering  
**Course:** Machine Learning Lab  
**Instructor:** Engr. Kamran Khan  
**Project:** Retinal Visual Acuity Classification Using Machine Learning  
**Academic Year:** 2026

---

## Disclaimer

This project is developed as part of an academic Machine Learning Lab. It is not a clinically validated diagnostic system and must not be used as a substitute for professional ophthalmological assessment.
