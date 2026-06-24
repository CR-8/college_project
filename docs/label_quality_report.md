# Label Quality Report — Risk & Health Targets

## Risk Target (`accident_severity` / `is_high_risk`)

### Source
- **Current:** Synthesised from `accidents.csv` → severity 0/1/2 → binarised at ≥1 (high risk)
- **Real proxy:** `accidents.csv` severity column (mocked, not real traffic police data)

### Quality Issues
| Issue | Severity | Mitigation |
|-------|----------|------------|
| Synthetic labels are perfectly separable | High | Will produce inflated ROC-AUC vs real data |
| No temporal accident correlation | Medium | Real accidents cluster by time-of-day / weather |
| No spatial accident correlation | Medium | Intersection-level risk missing entirely |

### Improvement Path
1. Source KA-RTIS (Karnataka Road Traffic Information System) incident feed — even 100 real records would validate synthetic pipeline
2. Add geo-clustering: cross-reference accident location with corridor geometry
3. Implement label smoothing: convert binary risk → continuous 0–1 via exposure weighting

---

## Health Target (`health_status`)

### Source
- **Current:** `health_training.csv` — synthesised from `kms_run % service_interval`
- **Logic:** `GOOD` if kms < interval × 0.9, `NEEDS_SERVICE` if kms < interval × 1.1, `CRITICAL` otherwise

### Quality Issues
| Issue | Severity | Mitigation |
|-------|----------|------------|
| No engine diagnostics used | High | Real OBD-II data would reveal intermittent failures |
| No temporal degradation curve | Medium | Battery/tyre degradation is non-linear |
| Single threshold per vehicle type | Low | Could be refined per vehicle model |

### Improvement Path
1. Integrate Airtable `health_status` column when available (falls through to synthetic)
2. Add `fleet_health` classifier that combines: kms data + last-service-date + engine temperature trend (if available)
3. Implement calibration: compare predicted health % vs actual workshop findings quarterly

---

## Maintenance Cost Target

### Source
- **Current:** `maintenance_training.csv` — formula: `₹2000 + age_yrs×1500 + speed_avg²×0.5 + noise`

### Quality Issues
| Issue | Severity | Mitigation |
|-------|----------|------------|
| No real invoice amounts | Critical | Without real workshop data this is a toy |
| No part-cost differentiation | Medium | OEM vs aftermarket pricing missing |
| No labour-charge variation | Low | Labour rates are relatively stable within Bengaluru |

### Improvement Path
1. Partner with 1–2 fleet workshops for anonymised invoice data
2. Build feature: `expected_part_cost = lookup(vehicle_model, repair_type)`
3. Re-train with eXtreme Gradient Boosting on real + synthetic (weighted) data

*Last updated: 2026-06-23*
