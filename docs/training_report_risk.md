# Risk Model — Training Report

- **Trained at:** 2026-06-23T07:27:54 UTC
- **Data source:** `REAL_DATA:US Accidents (2016-2025)`
- **Data type:** **REAL DATA**
- **Training rows:** 50000
- **Class distribution:** 19881 pos (39.8%), 30119 neg (60.2%)
- **SMOTE applied:** True
- **Model:** RandomForest (threshold-optimized)

## Threshold-Optimized Metrics

- **Best threshold:** 0.316
- **Accuracy:** 0.4199
- **Precision:** 0.4051
- **Recall:** 0.9794
- **F1 Score:** 0.5731
- **ROC-AUC:** 0.5891

## Default Threshold (0.5) Metrics

- **Accuracy:** 0.5721
- **Precision:** 0.4645
- **Recall:** 0.4985
- **F1 Score:** 0.4809

## Confusion Matrix

| | Pred Neg | Pred Pos |
|---|---|---|
| Actual Neg | 305 | 5719 |
| Actual Pos | 82 | 3894 |

## Classification Report

```
              precision    recall  f1-score   support

           0       0.79      0.05      0.10      6024
           1       0.41      0.98      0.57      3976

    accuracy                           0.42     10000
   macro avg       0.60      0.52      0.33     10000
weighted avg       0.64      0.42      0.29     10000

```

## Calibration

- **Expected Calibration Error (ECE):** 0.1005

| Bin Mean | Fraction Positives |
|----------|-------------------|
| 0.188 | 0.000 |
| 0.270 | 0.192 |
| 0.361 | 0.305 |
| 0.452 | 0.377 |
| 0.543 | 0.459 |
| 0.633 | 0.501 |
| 0.727 | 0.636 |

## Interpretation

- ROC-AUC **0.589**: weak discriminative ability.
- Optimal threshold **0.32** gives F1 **0.573**.