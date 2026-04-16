# ec-encounter-fp-prediction

A PySpark-based machine learning pipeline for predicting **Family Planning (FP) use at Visit 1** among eligible couples enrolled in a community health programme. This is an accuracy-maximised pipeline (v3) that diagnoses and breaks through a known 71% ceiling using five targeted fixes rooted in longitudinal data and advanced ML techniques.

---

## Overview

The pipeline ingests enrollment and longitudinal encounter data (`ECencounter.xlsx`), engineers 70+ features, recovers missing labels from future visits, and trains an ensemble of seven classifiers — selecting the best via Bayesian hyperparameter search and threshold-optimised evaluation.

### The Problem

> An unlimited Random Forest scored **1.00 on train** but only **0.68 on test** — a 0.31 gap indicating severe underfitting of signal. Enrollment features alone (age, parity, slum, schooling…) cap out at ~AUC 0.73.

### The Solution — 5 Root-Cause Fixes

| Fix | Description |
|-----|-------------|
| **FIX 1** | Longitudinal aggregation — FP use at visits 2–6 used as predictive features |
| **FIX 2** | Missing-target imputation — V1 labels inferred from future visits, recovering ~400–600 rows |
| **FIX 3** | 70+ engineered features — obstetric ratios, binary flags, polynomial/interaction terms, rate features |
| **FIX 4** | Calibrated probabilities + optimal threshold tuning on the validation set |
| **FIX 5** | Bayesian hyperparameter search (Optuna, 60 trials) + 10-fold cross-validation |

---

## Dataset

- **Source file:** `ECencounter.xlsx`
- **Original rows:** 3,051
- **Target variable:** `Monthly needs assessment_1_ Whether using any family planning method currently` (binary: Yes / No)
- **Missing target rows recovered:** ~400–600 via longitudinal inference

---

## Tech Stack

- **PySpark 3.5** — distributed data session and preprocessing
- **scikit-learn** — model training, cross-validation, calibration, SMOTE
- **XGBoost / LightGBM / CatBoost** — gradient boosting classifiers
- **Optuna** — Bayesian hyperparameter optimisation
- **SHAP** — model explainability
- **imbalanced-learn** — SMOTE, ADASYN, SMOTETomek for class balancing
- **pandas / NumPy / matplotlib / seaborn** — data wrangling and visualisation

---

## Pipeline Architecture

```
ECencounter.xlsx
      │
      ▼
 Spark Session (6 GB driver memory)
      │
      ▼
 Label Recovery (V2–V6 inference) ──► +~600 rows
      │
      ▼
 Feature Engineering (70+ features)
   ├── Obstetric ratios & binary flags
   ├── Polynomial / interaction terms
   ├── Rate features
   └── Longitudinal FP signal (V2–V6 means, max, consistency)
      │
      ▼
 Train / Val / Test Split (70 / 15 / 15)
      │
      ▼
 SMOTE (training set only)
      │
      ▼
 7 Base Models trained:
   Logistic Regression, Random Forest, Extra Trees,
   Gradient Boosting, XGBoost, LightGBM, CatBoost
      │
      ▼
 Ensemble: Stacking + Soft Voting
      │
      ▼
 Optuna Bayesian Tuning (60 trials, best model)
      │
      ▼
 Probability Calibration (isotonic regression)
      │
      ▼
 Threshold Optimisation (F1-maximised on validation)
      │
      ▼
 Final Evaluation → Confusion Matrix, ROC, PR Curves, SHAP
      │
      ▼
 Artifact Export → ec_model_v3/
```

---

## Output Artifacts

Saved to `./ec_model_v3/` (or `/content/ec_model_v3/` in Colab):

| File | Description |
|------|-------------|
| `best_model.pkl` | Best trained classifier |
| `calibrated_model.pkl` | Isotonic-calibrated probability model |
| `scaler.pkl` | StandardScaler fitted on training data |
| `imputer.pkl` | Median imputer for missing values |
| `feature_names.pkl` | Ordered list of feature names |
| `metadata.pkl` | Model name, threshold, test metrics, training metadata |

---

## Inference

```python
from predict import predict_fp
import pandas as pd

new_data = pd.read_excel("new_couples.xlsx")
results = predict_fp(new_data)
print(results)
# Returns: fp_use_probability, predicted_fp_use, confidence, risk_tier
```

Risk tiers: `Low` (0–0.33) · `Medium` (0.33–0.66) · `High` (0.66–1.0)

---

## Installation

```bash
# Python 3.8+
pip install pyspark==3.5.0 xgboost lightgbm catboost imbalanced-learn \
            optuna shap openpyxl joblib scikit-learn

# Java required for PySpark
# Ubuntu / Debian:
apt-get install -y openjdk-11-jdk-headless
export JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64
```

### Google Colab

The notebook auto-detects Colab and installs all dependencies. Simply open the notebook and upload `ECencounter.xlsx` when prompted.

---

## Running the Notebook

```bash
jupyter notebook EC_Encounter_PySpark.ipynb
```

Cells are numbered 01–29 and designed to run top-to-bottom:

| Cell Range | Stage |
|------------|-------|
| 01–02 | Install & Spark session setup |
| 03–04 | Load data & label recovery |
| 05–07 | Feature engineering & matrix build |
| 08 | Preprocessing (encode, impute, scale) |
| 09–11 | EDA (distributions, correlations, pairplot) |
| 12 | Train/val/test split + SMOTE |
| 13–15 | Train 7 models, ensembles, Optuna tuning |
| 16–17 | Calibration & threshold optimisation |
| 18–23 | Final evaluation, SHAP, 10-fold CV |
| 24–27 | Save artifacts, reload verification, inference demo |
| 28–29 | Spark stop & final summary |

---

## Top Predictive Features

Based on feature importance and SHAP analysis, the strongest signals are:

- `fp_use_future_mean` — consistency of FP use across future visits (longitudinal)
- `enrolment_months` — duration enrolled in the programme
- `age_sq` / `age_years` — non-linear age effect
- `enl_Age of youngest child` / `youngest_child_age`
- `Slum` — geographic vulnerability indicator
- `parity_x_age` — interaction between parity and maternal age
- `fp_ever_used` / `fp_consistent_user` — longitudinal FP behaviour flags

---

## Evaluation Metrics

All metrics are reported on a held-out 15% test set with the optimal classification threshold:

- Accuracy
- AUC-ROC
- F1-Score
- Average Precision (PR-AUC)
- Sensitivity & Specificity

---

## Project Structure

```
ec-encounter-fp-prediction/
├── EC_Encounter_PySpark.ipynb   # Main pipeline notebook
├── ECencounter.xlsx             # Input data (not tracked in git)
├── ec_model_v3/                 # Saved model artifacts (generated)
│   ├── best_model.pkl
│   ├── calibrated_model.pkl
│   ├── scaler.pkl
│   ├── imputer.pkl
│   ├── feature_names.pkl
│   └── metadata.pkl
└── README.md
```

---

## Notes

- The use of future visit FP data (V2–V6) as features for predicting V1 is intentional and valid in a **programme evaluation** context — the goal is retrospective prediction using all available programme data, not prospective real-time deployment.
- For truly prospective inference (predict before any visits occur), remove the `fp_use_v*` and `fp_use_future_*` feature columns.
- SMOTE is applied **only to the training set** to prevent data leakage.

---

## Initial Commit Message

```
feat: add accuracy-maximised FP use prediction pipeline (v3)

- PySpark-based ML pipeline predicting family planning use at Visit 1
- 5 root-cause fixes applied to break through 71% accuracy ceiling:
  * Longitudinal FP signal (V2–V6) added as features
  * Missing V1 labels recovered from future visits (+~600 rows)
  * 70+ engineered features: obstetric ratios, interactions, rate terms
  * Probability calibration + F1-optimised threshold selection
  * Bayesian hyperparameter tuning via Optuna (60 trials) + 10-fold CV
- 7 classifiers benchmarked: LR, RF, ET, GB, XGBoost, LightGBM, CatBoost
- Stacking and soft-voting ensembles included
- SHAP explainability, ROC/PR curves, confusion matrices
- Inference function with risk-tier output (Low / Medium / High)
- Artifact export: model, scaler, imputer, metadata (joblib)
- Compatible with Google Colab and local Jupyter environments
```
