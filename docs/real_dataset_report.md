# Real Dataset Integration Report

This document catalogs all datasets available through the KaggleHub registry system and tracks whether training uses real or synthetic data.

---

## Traffic Datasets

### Primary Source Order

| Priority | Dataset | Owner | Real? | Rows | Target | Status |
|----------|---------|-------|-------|------|--------|--------|
| 1 | METR-LA | metr-la | ✅ Real | 65M+ | traffic_volume | Ready via kagglehub |
| 2 | Traffic Volume Dataset | ronitjain | ✅ Real | 48K+ | traffic_volume | Ready via kagglehub |
| 3 | Traffic Prediction Dataset | fedesoriano | ✅ Real | 12K+ | Traffic_Volume | Ready via kagglehub |
| 4 | India Traffic Dataset | preethamgouda | ✅ Real | 20K+ | Traffic_Volume | Ready via kagglehub |
| — | Synthetic fallback | — | ❌ Synthetic | Configurable | volume_vph | Always available |

### Dataset Details

**METR-LA** (`metr-la/metr-la`)
- 4 months of loop detector data from 207 sensors on LA highways
- 65M+ rows of traffic volume + speed
- Schema: `timestamp, sensor_id, traffic_volume, temperature, precipitation, wind_speed`
- Original feature mapping fills highway-geometry defaults (free_flow_speed=105 km/h, capacity=2000 vph)

**Traffic Volume Dataset** (`ronitjain/traffic-volume-dataset`)
- Hourly traffic on I-94 Westbound, Minneapolis-St Paul
- 48K+ rows with weather features
- Schema: `date_time, traffic_volume, temp, rain_1h, snow_1h, ...`
- Feature mapping fills metro defaults (free_flow_speed=105 km/h, capacity=2400 vph)

**Traffic Prediction Dataset** (`fedesoriano/traffic-prediction-dataset`)
- Hourly traffic volume with weather
- Schema: `Hour, Temperature, Rainfall, Traffic_Volume, Day_of_week`
- Feature mapping fills city defaults (free_flow_speed=90 km/h, capacity=5000 vph)

**India Traffic Dataset** (`preethamgouda/banglore-city-traffic-dataset`)
- Bangalore city traffic with weather and road conditions
- Schema: `DateTime, Hour, Temperature, Rain, Traffic_Volume`
- Feature mapping fills Bangalore defaults (free_flow_speed=40 km/h, capacity=7000 vph)

---

## Accident/Risk Datasets

### Primary Source Order

| Priority | Dataset | Owner | Real? | Rows | Severity | Status |
|----------|---------|-------|-------|------|----------|--------|
| 1 | US Accidents (2016-2025) | sobhanmoosavi | ✅ Real | 4.2M | 1-4 scale | Ready via kagglehub |
| 2 | India Road Accidents | khushikyad001 | ✅ Real | 100K+ | 1-3 scale | Ready via kagglehub |
| 3 | UK Road Traffic Accidents | daveianhickey | ✅ Real | 100K+ | 1-3 scale | Ready via kagglehub |
| — | Synthetic fallback | — | ❌ Synthetic | Configurable | is_high_risk | Always available |

### Dataset Details

**US Accidents (2016-2025)** (`sobhanmoosavi/us-accidents`)
- 4.2M accident records across 49 US states
- Severity 1-4 scale (≥3 = high risk)
- Weather: Temperature(F), Precipitation(in), Wind_Speed(mph)
- Automatic unit conversion: F→C, inches→mm, mph→km/h
- 50K row sample cap for memory efficiency

**India Road Accidents** (`khushikyad001/india-road-accident-dataset-predictive-analysis`)
- Indian road accidents with weather and road conditions
- Severity 1-3 scale (≥2 = high risk)
- 100K+ records

**UK Road Traffic Accidents** (`daveianhickey/road-traffic-accidents-uk-2019`)
- UK accident records 2019
- Severity 1-3 scale (≥2 = high risk)
- With weather conditions

---

## Training Output Labeling

Every training run emits its data source as the first output line:

| Output | Meaning |
|--------|---------|
| `REAL_DATA:METR-LA` | Real traffic from METR-LA |
| `REAL_DATA:US Accidents (2016-2025)` | Real accidents from US dataset |
| `SYNTHETIC_FALLBACK` | No real data found; synthetic used |

All metrics artifacts (`traffic_metrics.json`, `risk_metrics.json`, `model_metadata.json`) include a `data_type` field:
- `"REAL"` — metrics are on real-world data
- `"SYNTHETIC"` — metrics are for demonstration only

---

## How to Use

### Real Data Mode (KaggleHub)

```bash
# Install kagglehub
pip install kagglehub

# Authenticate (one-time)
# Place Kaggle API token at ~/.kaggle/kaggle.json

# Train with real data
python scripts/train_models.py --kaggle
python scripts/train_traffic_enhanced.py
python scripts/train_risk_enhanced.py
```

### Fallback Mode

```bash
# No KaggleHub needed — always works
python scripts/train_models.py                # synthetic
python scripts/train_models.py --traffic-csv ... --accidents-csv ...  # local CSVs
```

---

## Auto-Fallback Logic

```
Try KaggleHub
├── Source 1 (METR-LA) → success? → REAL_DATA:METR-LA
├── Source 1 → fail → Source 2 → success? → REAL_DATA:Traffic Volume Dataset
├── Source 2 → fail → Source 3 → success? → REAL_DATA:Traffic Prediction Dataset
├── Source 3 → fail → Source 4 → success? → REAL_DATA:India Traffic Dataset
└── All fail → SYNTHETIC_FALLBACK (logged as warning)
```

Same cascade pattern for accident datasets. Each `—kaggle-only` flag converts fallback to hard failure.

*Last updated: 2026-06-23*
