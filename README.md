# CustomerGuard AI — E-Commerce Customer Churn Prediction System

[![Python](https://img.shields.io/badge/Python-3.13-3B82F6?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Random%20Forest-8B5CF6?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-06B6D4)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-SaaS%20Dashboard-EF4444?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-10B981)](https://shap.readthedocs.io/)

> **Growfinix Machine Learning Internship — Task 3**  
> An end-to-end, leak-free machine learning system and dark-navy SaaS analytics dashboard that predicts which e-commerce customers are at risk of churning, compares **Random Forest** and **XGBoost** classifiers rigorously, and explains individual predictions using **SHAP**.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Problem Statement](#problem-statement)
3. [Dataset Information & Source](#dataset-information--source)
4. [Key Data Quality Audit Findings](#key-data-quality-audit-findings)
5. [Technologies Used](#technologies-used)
6. [Project Architecture](#project-architecture)
7. [Trained Model Artifacts](#trained-model-artifacts)
8. [Installation Instructions](#installation-instructions)
9. [Execution Commands](#execution-commands)
10. [Model Training & Leakage Prevention](#model-training--leakage-prevention)
11. [Evaluation Results](#evaluation-results)
12. [Dashboard Screenshots](#dashboard-screenshots)
13. [Explainability & Key Business Insights](#explainability--key-business-insights)
14. [Limitations](#limitations)
15. [Future Improvements](#future-improvements)

---

## Project Overview

**CustomerGuard AI** helps e-commerce retention teams move from reactive churn reporting to proactive intervention. The platform ingests customer behavioral, engagement, transactional, and service interaction metrics to:

- Audit data quality (missingness, label inconsistencies, outliers, and hidden duplicate profiles).
- Engineer behavioral ratios inside a scikit-learn `Pipeline` (zero data leakage).
- Train, tune, and compare **Random Forest** and **XGBoost** classifiers with class-imbalance handling.
- Deliver an interactive **5-page dark-navy Streamlit SaaS dashboard** with real-time single-customer scoring, batch CSV scoring, and local **SHAP** explanations.

---

## Problem Statement

Acquiring a new e-commerce customer costs significantly more than retaining an existing one. With an observed churn rate of **16.84%** (class imbalance ratio **4.94 : 1**), relying on raw accuracy or manual heuristics fails to identify high-risk customers early enough. CustomerGuard AI optimizes minority-class **F1-score** and **ROC-AUC** to capture likely churners accurately while providing actionable risk tiers (**Low**, **Medium**, **High**) and transparent feature attributions.

---

## Dataset Information & Source

- **Dataset:** *E-Commerce Customer Churn Dataset* (public Kaggle benchmark)
- **Kaggle Source:** [Ecommerce Customer Churn Analysis and Prediction](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction)
- **Direct Public Mirror:** [GitHub Mirror (`E Commerce Dataset.xlsx`, sheet `E Comm`)](https://github.com/Leangonplu/Ecommerce_Customer_Churn_Analysis_and_Prediction/raw/main/E%20Commerce%20Dataset.xlsx)
- **Raw File Location:** `data/raw/ecommerce_churn_raw.xlsx`
- **Records:** **5,630** customers × **20** columns (1 ID column, 1 binary target `Churn`, **18** input features: 13 numeric, 5 categorical)
- **Target Variable:** `Churn` — `0` = Retained/Active (**4,682** | **83.16%**), `1` = Churned (**948** | **16.84%**)

### License, Attribution & Why the Raw Dataset Is Not Committed

- **Author:** Ankit Verma (Kaggle)
- **License:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (*Attribution–NonCommercial–ShareAlike 4.0 International*)
- **Repository Policy:** To respect third-party licensing (non-commercial & ShareAlike terms), the raw and processed dataset files (`data/raw/ecommerce_churn_raw.xlsx` and `data/processed/ecommerce_churn_cleaned.csv`) are **excluded via `.gitignore`** and not redistributed in this repository.
- **Modifications Performed Locally by Pipeline:** Label standardization (`Phone`→`Mobile Phone`, `CC`→`Credit Card`, `COD`→`Cash on Delivery`, `Mobile`→`Mobile Phone`), training-fold median/mode imputation, deduplication of 556 identical 18-feature profiles before splitting, and creation of 10 behavioral/interaction features.

### How to Obtain the Dataset

1. **Kaggle Web Download (Recommended):** Visit [Ecommerce Customer Churn Analysis and Prediction](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction), download `E Commerce Dataset.xlsx`, and place it at:
   ```text
   data/raw/ecommerce_churn_raw.xlsx
   ```
2. **Kaggle CLI (requires `~/.kaggle/kaggle.json`):**
   ```bash
   kaggle datasets download -d ankitverma2010/ecommerce-customer-churn-analysis-and-prediction -p data/raw --unzip
   ```
3. **Or Upload via Dashboard:** Launch `streamlit run app.py` and use the sidebar **Upload Custom Dataset (CSV/XLSX)** control.

*(If you run `python train.py` once after placing the raw file, it recreates `data/processed/ecommerce_churn_cleaned.csv`, reports, and models reproducibly.)*

### Schema Transparency Note

This project uses the genuine public Kaggle dataset without inventing synthetic customer records. Columns present include `CustomerID`, `Tenure`, `PreferredLoginDevice`, `CityTier`, `WarehouseToHome`, `PreferredPaymentMode`, `Gender`, `HourSpendOnApp`, `NumberOfDeviceRegistered`, `PreferedOrderCat`, `SatisfactionScore`, `MaritalStatus`, `NumberOfAddress`, `Complain`, `OrderAmountHikeFromlastYear`, `CouponUsed`, `OrderCount`, `DaySinceLastOrder`, `CashbackAmount`, and `Churn`.

*(Fields such as customer age, explicit subscription tier name, and total cumulative purchase value are not part of this source dataset.)*

If you wish to test another dataset matching this schema (or if Kaggle requires authentication in your environment), use the **Upload Custom Dataset (CSV/XLSX)** expander inside the Streamlit sidebar.

---

## Key Data Quality Audit Findings

Automated Phase 3 EDA (`reports/eda_summary.json`) identified and handled four real-world data issues:

1. **Missing Values (1,856 total cells across 7 numeric columns):**
   - `DaySinceLastOrder` (307 | 5.45%), `OrderAmountHikeFromlastYear` (265 | 4.71%), `Tenure` (264 | 4.69%), `OrderCount` (258 | 4.58%), `CouponUsed` (256 | 4.55%), `HourSpendOnApp` (255 | 4.53%), `WarehouseToHome` (251 | 4.46%).
   - Handled via training-fold median imputation inside `EcommerceFeatureEngineer` (zero test leakage).
2. **Inconsistent Category Labels:**
   - `PreferredLoginDevice`: `Phone` → `Mobile Phone`
   - `PreferredPaymentMode`: `CC` → `Credit Card`, `COD` → `Cash on Delivery`
   - `PreferedOrderCat`: `Mobile` → `Mobile Phone`
3. **Subtle Duplicate Feature Profiles (Leakage Discovery!):**
   - `0` full-row duplicates (unique `CustomerID`s), **but `556` rows share identical values across all 18 input features** with `0` conflicting churn labels.
   - To guarantee honest generalization metrics, these duplicates are **removed before stratified train/test splitting**, leaving **5,074 unique feature profiles** (`4,059` train / `1,015` test).
4. **Outliers (IQR audit):**
   - Documented in `reports/eda_summary.json` and `reports/figures/04_outlier_investigation.png` (e.g., `WarehouseToHome` up to 127, `NumberOfAddress` up to 22, `DaySinceLastOrder` up to 46, `Tenure` up to 61). Extreme warehouse distance skew is mitigated with `LogWarehouseToHome = log1p(WarehouseToHome)`.

---

## Technologies Used

- **Core:** Python 3.13, Pandas, NumPy, SciPy, Joblib, OpenPyXL
- **Machine Learning:** Scikit-learn (`RandomForestClassifier`, `Pipeline`, `ColumnTransformer`, `RandomizedSearchCV`, `StratifiedKFold`), XGBoost (`XGBClassifier`)
- **Explainability:** SHAP (`TreeExplainer`)
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Web Dashboard:** Streamlit

---

## Project Architecture

### System Data Flow

```mermaid
flowchart LR
    A["Raw Dataset<br/>(5,630 x 20)"] --> B["Schema Audit & EDA<br/>(src/preprocessing.py)"]
    B --> C["Deduplicate 18-Feature<br/>Profiles (5,074 Unique)"]
    C --> D["Stratified Split<br/>(4,059 Train / 1,015 Test)"]
    D --> E["sklearn Pipeline<br/>(Feature Engineer + OHE)"]
    E --> F["Random Forest<br/>(5-Fold Stratified CV)"]
    E --> G["XGBoost<br/>(scale_pos_weight + CV)"]
    F --> H["Evaluation & Selection<br/>(F1 / ROC-AUC / PR-AUC)"]
    G --> H
    H --> I["Saved Artifacts<br/>(models/ & SHAP)"]
    I --> J["Streamlit SaaS Dashboard<br/>(app.py — 5 Pages)"]
```

### Folder Structure

```text
CustomerGuard-AI/
│
├── app.py                        # Dark-navy 5-page Streamlit SaaS dashboard
├── train.py                      # End-to-end EDA, tuning, training, SHAP & reporting CLI
├── predict.py                    # Single & batch CSV inference + local SHAP helper
├── config.py                     # Paths, schema, thresholds & UI theme constants
├── requirements.txt              # Compatible Python dependencies
├── README.md                     # Project documentation
├── .gitignore                    # Excludes caches, venvs, secrets & raw datasets
│
├── data/
│   ├── raw/                      # Place downloaded ecommerce_churn_raw.xlsx here (.gitkeep)
│   └── processed/                # Generated cleaned CSV (.gitignored) & split metadata
│       └── train_test_splits.joblib
│
├── models/
│   ├── random_forest_pipeline.joblib
│   ├── xgboost_pipeline.joblib
│   ├── best_model_meta.json
│   ├── model_comparison.csv
│   ├── model_comparison.json
│   ├── feature_importances.csv
│   └── shap_artifacts.joblib
│
├── notebooks/
│   └── CustomerGuard_AI_EDA_and_Modeling.ipynb
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py          # Loading, validation, EDA audit & ColumnTransformer
│   ├── feature_engineering.py    # Leakage-free domain transformer (10 engineered features)
│   ├── model_training.py         # Deduplicated stratified split, RF/XGB tuning & SHAP
│   ├── evaluation.py             # Metrics, ROC/PR curves, best-model selection & report
│   └── visualization.py          # Dark-navy Matplotlib/Seaborn figures
│
├── assets/
│   └── logo.svg
│
├── reports/
│   ├── eda_summary.json
│   ├── model_comparison_report.md
│   └── figures/                  # 7 publication-grade PNG charts
│
└── screenshots/                  # 6 live captures of the running Streamlit app
```

---

## Trained Model Artifacts

All serialized model artifacts in [`models/`](models/) are well below GitHub's 100 MB file limit and ready to load directly via `predict.py` or `app.py` without retraining:

| File | Size | Purpose |
| :--- | ---: | :--- |
| `models/xgboost_pipeline.joblib` | `2.05 MB` | **Selected best model** — full scikit-learn `Pipeline` (`preprocessor` + tuned `XGBClassifier`) |
| `models/random_forest_pipeline.joblib` | `17.45 MB` | Tuned `RandomForestClassifier` wrapped in the identical leakage-free `Pipeline` |
| `models/best_model_meta.json` | `1.1 KB` | Winning model name, test/CV metrics, best hyperparameters, and risk tier thresholds |
| `models/model_comparison.csv` | `0.3 KB` | Compact RF vs XGBoost summary metrics table |
| `models/model_comparison.json` | `45.2 KB` | Full evaluation payload (confusion matrices, ROC/PR curves, classification reports) |
| `models/feature_importances.csv` | `4.5 KB` | Merged Random Forest, XGBoost, and Mean `|SHAP|` importance scores |
| `models/shap_artifacts.joblib` | `205.2 KB` | Sampled test-set SHAP values and feature metadata for fast dashboard inspection |

> **Loading Example:**
> ```python
> import joblib
> pipeline = joblib.load("models/xgboost_pipeline.joblib")
> # Accepts raw 18-feature DataFrame directly (imputation & encoding run inside Pipeline)
> churn_probs = pipeline.predict_proba(X_new)[:, 1]
> ```

---

## Installation Instructions

```bash
# 1. Navigate into the project directory
cd CustomerGuard-AI

# 2. (Optional) Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Execution Commands

```bash
# 1. Run full end-to-end EDA, model tuning, evaluation, SHAP & report generation
python train.py

# 2. Test CLI single-customer inference (default sample profile)
python predict.py --model Best

# 3. Run batch CSV scoring
python predict.py --input path/to/customers.csv --output predictions.csv --model XGBoost

# 4. Launch the interactive Streamlit dashboard
streamlit run app.py
```

The dashboard opens locally at `http://localhost:8501`.

---

## Model Training & Leakage Prevention

- **Strict column isolation:** `CustomerID` and `Churn` are explicitly excluded from `X`.
- **Feature-profile deduplication:** 556 exact duplicate 18-feature rows are dropped prior to splitting (`5,074` unique customer profiles → `4,059` train / `1,015` test, stratified by `Churn`).
- **Pipeline encapsulation:** Training-fold median imputation, mode filling, label standardization, 10 engineered behavioral features (`CouponUsageRate`, `CashbackPerOrder`, `EngagementScore`, `IsNewCustomer`, `RecencyToTenureRatio`, `OrderGrowthRisk`, `ComplaintAndLowSat`, `OrdersPerAddress`, `LogWarehouseToHome`, `TenureGroup`), and `OneHotEncoder(handle_unknown='ignore')` all execute **inside** each CV fold via scikit-learn `Pipeline`.
- **Class imbalance handling:**
  - Random Forest tunes `class_weight` across `['balanced', 'balanced_subsample', None]`.
  - XGBoost computes `scale_pos_weight = n_neg / n_pos` strictly from `y_train` and tunes scaled variants.
- **Hyperparameter tuning:** 5-fold `StratifiedKFold` `RandomizedSearchCV` refitting on minority-class **F1-score** (tracking Accuracy, Precision, Recall, F1, and ROC-AUC).

---

## Evaluation Results

Actual measured metrics on the held-out deduplicated stratified test set (**1,015** unique customer profiles: `847` Retained, `168` Churned):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | CV F1 (5-fold) | Fit Time (s) | Tuning Time (s) | Selected Best |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Random Forest** | 0.9665 | 0.8807 | 0.9226 | 0.9012 | **0.9877** | 0.9612 | 0.8306 | **0.546** | 32.64 | No |
| **XGBoost** | **0.9724** | **0.9118** | **0.9226** | **0.9172** | 0.9835 | **0.9646** | **0.8657** | 0.607 | **11.58** | **Yes** |

### Why XGBoost Was Selected

XGBoost was chosen over Random Forest based on minority-class **F1-score** (`0.9172` vs `0.9012`), **Precision** (`0.9118` vs `0.8807`), **PR-AUC** (`0.9646` vs `0.9612`), and higher **5-fold CV F1** (`0.8657` vs `0.8306`) — rather than accuracy alone. Both models achieve identical test Recall (`0.9226`, capturing **155 / 168** churners).

### Confusion Matrices (Test Set)

- **Random Forest:** `TN=826`, `FP=21`, `FN=13`, `TP=155`
- **XGBoost:** `TN=832`, `FP=15`, `FN=13`, `TP=155`

*(Full classification reports and best hyperparameters are stored in [`reports/model_comparison_report.md`](reports/model_comparison_report.md).)*

---

## Dashboard Screenshots

| Home Dashboard | Customer Analytics |
| :---: | :---: |
| ![Home Dashboard](screenshots/01_home_dashboard.png) | ![Customer Analytics](screenshots/02_customer_analytics.png) |

| Model Performance | Churn Prediction Form |
| :---: | :---: |
| ![Model Performance](screenshots/03_model_performance.png) | ![Churn Prediction Form](screenshots/04_churn_prediction_form.png) |

| Churn Prediction & SHAP | Business Insights |
| :---: | :---: |
| ![Churn Prediction Result](screenshots/04_churn_prediction_result.png) | ![Business Insights](screenshots/05_business_insights.png) |

### EDA & Model Report Figures

- [`01_churn_and_missing.png`](reports/figures/01_churn_and_missing.png)
- [`02_correlation_heatmap.png`](reports/figures/02_correlation_heatmap.png)
- [`03_engagement_analysis.png`](reports/figures/03_engagement_analysis.png)
- [`04_outlier_investigation.png`](reports/figures/04_outlier_investigation.png)
- [`05_roc_and_metrics_comparison.png`](reports/figures/05_roc_and_metrics_comparison.png)
- [`06_confusion_matrices.png`](reports/figures/06_confusion_matrices.png)
- [`07_shap_feature_importance.png`](reports/figures/07_shap_feature_importance.png)

---

## Explainability & Key Business Insights

Top drivers by mean absolute **SHAP** impact (`XGBoost`, 400 test samples):

1. **Tenure** (`2.2635` mean |SHAP|) — Customers in their first 3 months churn at **41.86%**, vs **9.20%** (4–12m), **6.48%** (13–24m), and **0.00%** (25m+).
2. **Complain** (`0.9914`) — Recent complainants churn at **31.67%** vs **10.93%** without complaints (~2.9× higher).
3. **Saved Addresses** (`0.5699`) & **Cashback Amount** (`0.5660`) — Churned users average lower cashback (`$160.37` vs `$180.64`).
4. **Marital Status: Single** (`0.4826`) — Single customers churn at **26.73%** vs **11.52%** for Married customers.
5. **Preferred Order Category** — `Mobile Phone` buyers exhibit **27.40%** churn vs `Grocery` (`4.88%`).
6. **Payment Mode** — `Cash on Delivery` (`24.90%`) and `E wallet` (`22.80%`) show higher churn than `Credit Card` (`14.21%`).

> **Notable Dataset Quirk & Causal Disclaimer:** In this benchmark dataset, higher recorded `SatisfactionScore` values correlate slightly *positively* with churn (`11.51%` at score 1 vs `23.83%` at score 5). Furthermore, SHAP values and feature importances describe **statistical associations** used by the models — they do **not** prove causal relationships. Retention strategies should be validated via controlled A/B experiments.

---

## Limitations

- Single cross-sectional snapshot: no timestamps or sequential event logs to model exact time-to-churn or seasonal drift.
- Missing customer demographics (e.g., age) and explicit monetary transaction totals (GMV / AOV) in the source dataset.
- Noticeable anomaly in `SatisfactionScore` vs `Churn` relationship typical of this public Kaggle benchmark.
- Models are evaluated on static split rather than future-period out-of-time validation.

---

## Future Improvements

- Incorporate temporal survival analysis (Cox PH / time-to-churn) with longitudinal clickstream logs.
- Add probability calibration (`CalibratedClassifierCV`) and business-cost-sensitive threshold optimization.
- Deploy automated retraining + data/concept drift monitoring (e.g., Evidently / MLflow) and FastAPI inference endpoints.
- Integrate controlled A/B uplift modeling to prioritize *persuadable* churners rather than solely high-risk customers.

---

**Author:** Growfinix Machine Learning Intern — *Task 3 Submission (CustomerGuard AI)*
