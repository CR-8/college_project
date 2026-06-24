# System Architecture

## High-Level Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Streamlit Dashboard                          │
│  (Overview, Twin Map, Traffic Analytics, Risk, Scenario, Fleet)     │
└──────────┬────────────────────────────────────────────────┬─────────┘
           │ st.cache_resource / TTL                         │
           ▼                                                ▼
┌────────────────────────────┐         ┌──────────────────────────────┐
│      FastAPI REST Layer    │         │    Direct Service Calls       │
│  (corridors, predictions,  │         │    (when API is unavailable)  │
│   risk, scenarios, fleet)  │         │                              │
└──────────┬─────────────────┘         └──────────────┬───────────────┘
           │                                           │
           ▼                                           ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        TwinOrchestrator                              │
│  build_initial_state() → poll live + run inference → RoadState       │
│  simulate(scenario) → deep-clone, mutate, recompute                 │
└─────┬──────┬──────┬──────┬──────────────────────┬───────────────────┘
      │      │      │      │                      │
      ▼      ▼      ▼      ▼                      ▼
┌────────┐┌────────┐┌────────┐┌──────────────┐┌──────────────┐
│Weather ││Traffic ││  Risk  ││ LiveTraffic  ││  Mobility    │
│ Agent  ││ Agent  ││ Agent  ││    Agent     ││   Agent      │
│(Open-  ││(XGBoost││(Random ││(Mappls→TT→ML)││  (UMI)       │
│ Meteo) ││/heur.) ││Forest) ││              ││              │
└────────┘└────────┘└────────┘└──────────────┘└──────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                          RoadState (Pydantic v2)                     │
│  WeatherState + CorridorState[] + network_umi                       │
│  Immutable: clone_with_changes() → model_copy(deep=True)            │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                       System B — Fleet Intelligence                  │
│  AirtableClient → VehicleRepository → VehicleDataset                │
│  ModelRegistryB → maintenance_cost + health_classification          │
└─────────────────────────────────────────────────────────────────────┘
```

## Component Design

### 1. Configuration Layer (`src/config.py`)
- Pydantic v2 models for type-safe config
- YAML-based (corridors, endpoints, TTLs, model paths, LLM settings)
- Secret resolution: `os.environ → st.secrets → default`

### 2. State Model (`src/twin/road_state.py`)
- `RoadState` — top-level twin state (weather + corridors + UMI)
- `CorridorState` — per-corridor prediction/observation/risk/mobility
- `WeatherState` — temperature, precipitation, wind, humidity, condition
- Immutability: `clone_with_changes()` + `model_copy(deep=True)`

### 3. Domain Agents (`src/agents/`)
- **WeatherAgent** — Open-Meteo REST API, graceful fallback
- **TrafficAgent** — XGBoost/heuristic volume prediction
- **RiskAgent** — RandomForest/heuristic accident risk
- **MobilityAgent** — UMI computation (weighted congestion + risk + weather)
- **LiveTrafficAgent** — 3-stage congestion fallback + TomTom incidents
- **TwinChatAgent** — OpenAI-compatible LLM with tool calling

### 4. Scoring (`src/twin/scoring.py`)
- Pure functions: BPR congestion ratio, weather penalty, UMI formula
- Unit-testable, shared across all agents

### 5. Data Layer (`src/data/`)
- `road_network.py` — OSMnx + folium map rendering
- `dataset_validator.py` — Schema detection and validation
- `dataset_adapter.py` — Automatic CSV column mapping

### 6. API Layer (`api/`)
- FastAPI with 11 endpoints
- JWT authentication with 3 roles
- OpenAPI documentation

### 7. Fleet Intelligence (`system_b/`)
- Airtable client with exponential backoff
- Vehicle repository with enrichment pipeline
- ML models for health and maintenance cost

## Data Flow

```
Live Data Polling (TTL-cached):
  Weather ──→ WeatherAgent.fetch()
  Traffic ──→ LiveTrafficAgent.get_congestion()
  Incidents → LiveTrafficAgent.get_incidents()
  
  ↓
  
TwinOrchestrator.build_initial_state():
  1. Fetch weather
  2. Fetch incidents
  3. For each corridor:
     a. Predict volume (ML/heuristic)
     b. Get live congestion (Mappls→TomTom→ML)
     c. Predict risk (ML/heuristic)
     d. Match nearby incidents
  4. Compute UMI for all corridors
  5. Return populated RoadState

Scenario Simulation:
  1. Deep-clone RoadState
  2. Apply scenario deltas (rain, temp, volume, hour, closures)
  3. Re-run predictions (no live API calls)
  4. Return future state
```

## Technology Stack

| Layer | Technology | Rationale |
|---|---|---|
| Dashboard | Streamlit | Fast prototyping, data app focus |
| API | FastAPI | Performance, OpenAPI, async support |
| State | Pydantic v2 | Validation, immutability, serialization |
| ML | XGBoost, scikit-learn | Tabular data performance |
| Maps | folium + streamlit-folium | Interactive, no API key required |
| Data store | Airtable | No-infrastructure operational database |
| ML pipeline | scikit-learn Pipeline | Consistent preprocessing |
| Container | Docker Compose | One-command deployment |
