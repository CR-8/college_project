# CityTwin — Deployment Guide

## Prerequisites

- Docker & Docker Compose (recommended)
- Python 3.11+ (for local development)
- API keys (Mappls, TomTom) — optional, app runs on fallbacks

---

## Quick Start (Docker — Recommended)

```bash
# 1. Clone and set up environment
cp .env.example .env
# Edit .env with your API keys (optional)

# 2. Build and run
docker compose up -d

# 3. Access
# Dashboard: http://localhost:8501
# API:       http://localhost:8000
# Docs:      http://localhost:8000/docs
```

**Training models (one-shot):**

```bash
docker compose run train
```

---

## Local Development

```bash
# 1. Create virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1  # Windows
# source .venv/bin/activate  # Linux/Mac

# 2. Install dependencies
pip install -r requirements.txt

# 3. Optional: geo dependencies for OSM road geometry
pip install osmnx geopandas shapely

# 4. Set up environment
cp .env.example .env
# Edit .env with your API keys

# 5. Train models (or use synthetic defaults)
python scripts/train_traffic_enhanced.py
python scripts/train_risk_enhanced.py

# 6. Run dashboard
streamlit run app.py

# 7. Run API (separate terminal)
uvicorn api.main:app --reload --port 8000
```

---

## Configuration

| Variable | Required | Description |
|---|---|---|
| `MAPPLS_API_KEY` | No | Primary live congestion |
| `TOMTOM_API_KEY` | No | Secondary congestion + incidents |
| `OPENROUTER_API_KEY` | No | "Ask the Twin" chat (or GROQ/OpenAI) |
| `JWT_SECRET_KEY` | No | API auth (default: dev-only) |

All configuration lives in `configs/config.yaml` — edit corridors, endpoints, TTLs, and model paths there.

---

## Project Structure

```
college_project/
├── app.py                 # Streamlit dashboard (System A + B)
├── api/                   # FastAPI REST layer
│   ├── main.py            # App + health/metrics
│   └── routes/            # auth, corridors, predictions, risk, scenarios, fleet
├── src/                   # Core application
│   ├── agents/            # Weather, Traffic, Risk, Mobility, LiveTraffic, Chat
│   ├── twin/              # RoadState, scoring, features, model_registry, orchestration
│   ├── data/              # Road network, dataset validation, dataset adapter
│   ├── dashboard/         # Streamlit pages
│   └── evaluation/        # Ground-truth evaluation pipeline
├── scripts/               # Training pipelines
├── system_b/              # Fleet intelligence (System B)
├── tests/                 # Pytest suite
├── models/                # Trained artifacts (gitignored)
├── data/                  # Datasets (gitignored)
├── Dockerfile + docker-compose.yml
└── README.md
```

---

## API Endpoints

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/health` | No | Health check |
| GET | `/metrics` | No | System metrics |
| POST | `/auth/login` | No | Get JWT token |
| GET | `/auth/me` | JWT | Current user info |
| GET | `/corridors` | JWT | List corridors |
| GET | `/corridors/{id}` | JWT | Corridor detail |
| GET | `/predictions` | JWT | Traffic predictions |
| GET | `/risk` | JWT | Risk predictions |
| POST | `/scenarios` | Admin/Op | Run simulation |
| GET | `/fleet` | JWT | Fleet overview |
| GET | `/fleet/{reg}` | JWT | Vehicle detail |

---

## Users (Dev)

| Username | Password | Role |
|---|---|---|
| `admin` | `admin123` | Full access |
| `operator` | `operator123` | Read + simulate |
| `viewer` | `viewer123` | Read-only |

---

## Monitoring

- Structured JSON logging (stdout)
- Health endpoint: `/health`
- Metrics endpoint: `/metrics`
- Prediction logging via `src.monitoring`
- Evaluation history via `src.evaluation`

---

## Troubleshooting

| Problem | Likely Cause | Fix |
|---|---|---|
| Dashboard shows "heuristic" | Model artifacts missing | Run training scripts |
| Map shows straight lines | osmnx not installed | `pip install osmnx geopandas shapely` |
| No live data | API keys missing | Set env vars |
| Mappls 403 | Free quota exhausted | Increase TTL or add TomTom key |
