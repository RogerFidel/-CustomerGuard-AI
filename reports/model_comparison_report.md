# CustomerGuard AI — Model Comparison Report

**Selected Best Model:** `XGBoost`

> XGBoost was selected over Random Forest based on minority-class F1-score (0.9172 vs 0.9012), ROC-AUC (0.9835 vs 0.9877), and Recall (0.9226 vs 0.9226) — avoiding accuracy-only bias on an imbalanced dataset.

## Test Set Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | CV F1 | Fit Time (s) | Tuning Time (s) | Best |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Random Forest | 0.9665 | 0.8807 | 0.9226 | 0.9012 | 0.9877 | 0.9612 | 0.8306 | 0.546 | 32.64 | No |
| XGBoost | 0.9724 | 0.9118 | 0.9226 | 0.9172 | 0.9835 | 0.9646 | 0.8657 | 0.607 | 11.58 | Yes |

## Random Forest

- **Best Hyperparameters:** `{'n_estimators': 300, 'min_samples_split': 2, 'min_samples_leaf': 1, 'max_features': 0.4, 'max_depth': 16, 'class_weight': 'balanced'}`
- **Confusion Matrix (Test Set):** TN=826, FP=21, FN=13, TP=155

```text
precision    recall  f1-score   support

Retained (0)       0.98      0.98      0.98       847
 Churned (1)       0.88      0.92      0.90       168

    accuracy                           0.97      1015
   macro avg       0.93      0.95      0.94      1015
weighted avg       0.97      0.97      0.97      1015
```

## XGBoost

- **Best Hyperparameters:** `{'subsample': 1.0, 'scale_pos_weight': 3.77, 'reg_lambda': 2.0, 'reg_alpha': 0.5, 'n_estimators': 500, 'min_child_weight': 1, 'max_depth': 7, 'learning_rate': 0.05, 'colsample_bytree': 1.0}`
- **Confusion Matrix (Test Set):** TN=832, FP=15, FN=13, TP=155

```text
precision    recall  f1-score   support

Retained (0)       0.98      0.98      0.98       847
 Churned (1)       0.91      0.92      0.92       168

    accuracy                           0.97      1015
   macro avg       0.95      0.95      0.95      1015
weighted avg       0.97      0.97      0.97      1015
```

## Top Predictive Features (SHAP / Tree Importance)

| Rank | Feature | RF Importance | XGB Importance | Mean |SHAP| |
| ---: | :--- | ---: | ---: | ---: |
| 1 | Tenure | 0.2066 | 0.1900 | 2.2635 |
| 2 | Complain | 0.0553 | 0.0713 | 0.9914 |
| 3 | Saved Addresses | 0.0373 | 0.0311 | 0.5699 |
| 4 | Cashback Amount ($) | 0.0786 | 0.0282 | 0.5660 |
| 5 | Marital Status: Single | 0.0148 | 0.0374 | 0.4826 |
| 6 | Satisfaction Score | 0.0344 | 0.0273 | 0.4290 |
| 7 | Warehouse to Home Dist. | 0.0300 | 0.0164 | 0.4066 |
| 8 | City Tier | 0.0202 | 0.0346 | 0.3689 |
| 9 | Cashback per Order ($) | 0.0523 | 0.0164 | 0.3682 |
| 10 | Recency / Tenure Ratio | 0.0480 | 0.0201 | 0.3133 |
| 11 | Order Amount Hike (%) | 0.0302 | 0.0139 | 0.2927 |
| 12 | Days Since Last Order | 0.0278 | 0.0256 | 0.2683 |

> **Note on Interpretability:** Feature importance and SHAP values explain how the trained models rely on statistical associations in the data to compute predicted churn risk; they do **not** prove causal relationships.
