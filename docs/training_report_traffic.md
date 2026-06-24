# Traffic Model — Training Report

- **Trained at:** 2026-06-23T07:27:13 UTC
- **Data source:** `REAL_DATA:Traffic Volume Dataset`
- **Data type:** **REAL DATA**
- **Training rows:** 48204
- **TimeSeriesSplit folds:** 5
- **Model:** XGBoost Regressor

## Hyperparameters

- **n_estimators:** `400`
- **max_depth:** `6`
- **learning_rate:** `0.05`
- **subsample:** `0.9`
- **colsample_bytree:** `0.9`
- **random_state:** `42`
- **n_jobs:** `-1`

## Walk-Forward Cross-Validation

| Fold | MAE (vph) | RMSE (vph) | MAPE (%) | R² | Test Size |
|------|-----------|------------|----------|----|-----------|
| 1 | 335.1 | 580.1 | 15.5 | 0.9163 | 8034 |
| 2 | 284.6 | 496.8 | 90.7 | 0.9394 | 8034 |
| 3 | 367.4 | 603.7 | 346680069613158400.0 | 0.8996 | 8034 |
| 4 | 248.6 | 436.9 | 10.3 | 0.9519 | 8034 |
| 5 | 288.5 | 512.5 | 13.7 | 0.9323 | 8034 |

### Cross-Validation Averages

- **Mean MAE:** 304.8 vehicles/hour
- **Mean RMSE:** 526.0 vehicles/hour
- **Mean MAPE:** 69336013922631704.0%
- **Mean R²:** 0.9279

## Hold-Out Test Performance

- **MAE:** 298.4 vph
- **RMSE:** 530.6 vph
- **MAPE:** 13.8%
- **R²:** 0.9273

## Benchmark: Model Comparison

| Model | MAE (vph) | RMSE (vph) | MAPE (%) | R² |
|-------|-----------|------------|----------|----|
| Mean Baseline | 1722.57 | 1967.68 | 171.1 | -0.0 |
| Linear Regression | 1568.22 | 1780.28 | 129.96 | 0.1814 |
| Random Forest | 300.25 | 540.44 | 13.53 | 0.9246 |
| XGBoost | 298.4 | 530.62 | 13.8 | 0.9273 |

## Feature Importance (XGBoost intrinsic)

| Feature | Importance |
|---------|-----------|
| hour | 0.6651 |
| is_weekend | 0.2099 |
| day_of_week | 0.1082 |
| temperature_c | 0.0096 |
| precipitation_mm | 0.0073 |
| wind_speed_kmh | 0.0000 |
| free_flow_speed_kmh | 0.0000 |
| length_km | 0.0000 |
| capacity_vph | 0.0000 |

## Interpretation

- The XGBoost model explains **92.8%** of traffic volume variance (CV).
- Average prediction error: **±305 vehicles/hour**.