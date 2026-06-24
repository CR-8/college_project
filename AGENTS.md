# Project Summary: CityTwin

## Goal
Backend project fusing **System A** (Digital Twin — traffic) and **System B** (Fleet Intelligence — vehicles) with 14 city-wide corridors, served via Streamlit dashboard and FastAPI REST API.

## Architecture
- Core logic in `src/` (twin, agents, config) and `system_b/` (Airtable client, ML, vehicle data)
- **Streamlit** dashboard (`app.py`) loads ML models directly for interactive analytics
- **FastAPI** backend (`api/`) exposes REST endpoints for corridors, predictions, fleet, risk
- Live APIs polled via `TwinOrchestrator` with `ThreadPoolExecutor(max_workers=14)` and 15s timeout per corridor
- Airtable client has exponential-backoff retry for 403/429/5xx

## Key Files
| File | Purpose |
|------|---------|
| `app.py` | Streamlit dashboard (Overview, Traffic, Fleet, Risk, System pages) |
| `api/main.py` | FastAPI app entry point |
| `src/twin/` | TwinOrchestrator, RoadState (pydantic), corridor config |
| `configs/config.yaml` | 14 corridor definitions |
| `system_b/data/` | Airtable client (retry), VehicleRepository/Dataset |
| `system_b/ml/` | Feature engineering, ModelRegistryB (XGBoost, RF predictions) |

## Conventions
- `TwinOrchestrator.build_initial_state()` builds the full `RoadState` with live + predicted data
- Airtable client uses exponential backoff for 403/429/5xx
- Streamlit dashboard uses `st.cache_resource` for bootstraps, 90s TTL for live state
- Dashboard falls back to heuristic predictions when live APIs time out

## Build / Run
```powershell
# Run Streamlit dashboard
streamlit run app.py

# Run API server
uvicorn api.main:app --reload

# Train models
python scripts/train_models.py
```
