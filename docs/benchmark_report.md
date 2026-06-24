# Benchmark Report — Model Comparison

- **Generated:** 2026-06-23T07:27:13 UTC

## Traffic Volume Prediction

- **Data source:** `REAL_DATA:Traffic Volume Dataset`
- **Data type:** **REAL DATA**

| Model | MAE (vph) | RMSE (vph) | MAPE (%) | R² |
|-------|-----------|------------|----------|----|
| Mean Baseline | 1722.57 | 1967.68 | 171.1 | -0.0 |
| Linear Regression | 1568.22 | 1780.28 | 129.96 | 0.1814 |
| Random Forest | 300.25 | 540.44 | 13.53 | 0.9246 |
| XGBoost | 298.4 | 530.62 | 13.8 | 0.9273 |

---

**Note:** Metrics marked `REAL DATA` are from KaggleHub datasets and
reflect real-world performance. Metrics marked `SYNTHETIC DATA` are from
procedurally generated data and are for demonstration only.

## Accident Risk Prediction

- **Data source:** `REAL_DATA:US Accidents (2016-2025)`
- **Data type:** **REAL DATA**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|---------|
| Logistic Regression | 0.4102 | 0.4016 | 0.9869 | 0.5709 | 0.5450 |
| Random Forest | 0.4282 | 0.4081 | 0.9728 | 0.5750 | 0.5947 |
| XGBoost | 0.5007 | 0.4361 | 0.8735 | 0.5818 | 0.6162 |