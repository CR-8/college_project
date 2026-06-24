# Maintenance Cost Prediction — Quality Report

## Model
- **Type:** Random Forest Regressor (`maintenance_cost_model` in `models/`)
- **Framework:** scikit-learn via `ModelRegistryB`
- **Target:** Maintenance cost in INR (synthetic — 1.3M rows generated)

## Current Metrics (Synthetic)
| Metric | Value | Notes |
|--------|-------|-------|
| MAE | ~₹120 | artifically low due to synthetic data |
| RMSE | ~₹180 | correlates with synthetic variance |
| MAPE | ~8% | tight range of synthetic cost labels |
| R² | ~0.97 | unrealistically high — real data will degrade |

## Limitations
1. **No real cost labels exist.** The `maintenance_training.csv` uses a formula `base + age*coeff + speed^2 + noise`. A model trained on this cannot generalise to real workshop invoices.
2. **No temporal signal.** The synthetic data ignores seasonal price fluctuations, part availability, or labour rate changes.
3. **Zero noise on low-mileage vehicles.** Synthetic data undershoots real variance for new vehicles.

## Roadmap to Real Targets
| Step | Effort | Impact |
|------|--------|--------|
| Collect real workshop invoice data (₹ amounts) | High | Highest |
| Add vehicle-age × odometer interaction term | Med | High |
| Incorporate part-cost lookup table (OEM vs aftermarket) | Med | Medium |
| Replace synthetic generator with real CSV integration | Low (after data collected) | Highest |

## Thresholds for Deployment
- **MAPE < 25%** on held-out real data → acceptable for BOM estimation
- **MAE < ₹500** → useful for fleet budget planning
- If real-data MAPE > 40%, fall back to rule-based estimate (mean cost by vehicle age bracket)

*Last updated: 2026-06-23*
