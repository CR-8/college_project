# CityTwin

> **● Live · Bengaluru road digital-twin + vehicle intelligence**

A single dark-themed **Streamlit** dashboard that fuses two systems:

- **System A — Digital Twin:** a real-time-ish twin of **25 Bengaluru road corridors**,
  combining live weather, live congestion and trained ML models into one Pydantic
  `RoadState`, with what-if simulation.
- **System B — Vehicle Intelligence:** an Airtable-backed fleet register with
  compliance tracking, per-vehicle analytics, registration forms, and **live ANPR**
  (YOLO vehicle detection + EasyOCR number-plate reading).

> "Real-time" means **TTL-cached polling**, not a streaming socket. Live sources
> (Open-Meteo, Mappls, TomTom) are polled and cached with short TTLs.

---

## Features

| Tab | What it does |
|---|---|
| **Overview** | Network KPIs (Urban Mobility Index, worst congestion, fleet health, active incidents), a responsive grid of all 25 corridor cards, and a **live ANPR camera** (image / **video** / webcam) — YOLO vehicle detection + EasyOCR plate reading; click a detected plate for full analytics. |
| **Live Twin** | Per-corridor detail: a Folium **dark map** (real OSM edges coloured by congestion, start/end markers, live TomTom incidents) and a **mobility radar** (TPS/SPS/IES/EIS/RS). Shows Current vs Simulated side by side after a simulation. |
| **Simulator** | What-if scenarios (Heavy Rain / Rush Hour Surge / Road Closure / Custom) on a **cloned** state — the live twin is never mutated. Current vs Future cards + a "what drove the change" decomposition. |
| **Fleet** | The vehicle register (real Airtable or synthetic demo): KPIs, an operational table (compliance-aware), and CSV export. |
| **Register** | Embedded Airtable **forms** for vehicle registration and usage logging — submissions flow straight into the base. |
| **Vehicle** | Detailed analytics for one vehicle: profile, compliance timeline, and usage charts (odometer / trip distance / average speed). Falls back to a VAHAN/demo lookup for plates not yet in the fleet. |

---

## Quick start

```bash
# Python 3.14
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell
pip install -r requirements.txt

streamlit run app.py
```

Then open the **Local URL** Streamlit prints (`http://localhost:8501`).

> ⚠️ **Use `localhost`, not the Network URL, if you want the live camera.** Browsers
> only allow camera/WebRTC on a **secure context** (`localhost` or HTTPS). On a LAN-IP
> origin you'll see *"navigator.mediaDevices is undefined"* — switch the camera to
> **Upload image** mode (works anywhere) or reopen the app at `http://localhost:8501`.

### Optional dependencies

```bash
# Real OSM road geometry on the Twin map (else straight corridor lines)
pip install osmnx geopandas shapely

# Live ANPR (vehicle detection + plate OCR + WebRTC streaming)
pip install ultralytics easyocr opencv-python streamlit-webrtc av
```

The YOLO + EasyOCR weights download on first use of the camera (needs internet once).

### Live ANPR — input modes

The Overview camera (toggle **"Enable ANPR"**) supports four inputs:

| Mode | Works on any origin? | Use |
|---|---|---|
| **Upload image** (default) | ✅ | ANPR on a photo — most reliable for reading a plate. |
| **Upload video** | ✅ | Samples ~1 frame/sec → peak/avg vehicle counts + unique plates (an observed **traffic-density** proxy). |
| **Snapshot** | localhost/HTTPS only | One webcam frame. |
| **Live (WebRTC)** | localhost/HTTPS only | Live annotated stream. |

Accuracy notes: detection uses YOLO at conf 0.25 / imgsz 960; plate OCR upscales the
vehicle crop, applies CLAHE contrast and an EasyOCR character **allowlist**, reassembles
split reads (`KA01` + `AB1234`), and applies structure-aware correction (state letters
vs. number digits). For best results use a **clear, front-on** plate image.

---

## Configuration

### API keys — `.env` (never hardcoded)

Create a `.env` in the project root (auto-loaded; keep comments on their own line):

```dotenv
MAPPLS_API_KEY=...        # primary live congestion (India)
TOMTOM_API_KEY=...        # live incidents + flow fallback
AIRTABLE_API_KEY=...      # or AIRTABLE_PAT / AIRTABLE_TOKEN — System B fleet
OPENROUTER_API_KEY=...    # optional
```

Resolution order is `os.environ` → `st.secrets`. **Everything degrades gracefully:**
no Mappls/TomTom key → model-derived congestion; no Airtable token → a synthetic demo
fleet; no vision models → the camera shows a clear notice.

### Corridors

The **25** corridors live in `configs/config.yaml` (`center` / `start` / `end`,
`capacity_vph`, `free_flow_speed_kmh`). `DASHBOARD_CORRIDOR_COUNT` in
`src/dashboard/data_loaders.py` controls how many the dashboard surfaces.

### Models (`models/`)

| Artifact | Used by |
|---|---|
| `traffic_xgb_model.joblib` + `traffic_preprocessing.joblib` | TrafficAgent (volume → congestion) |
| `risk_rf_model.joblib` + `risk_preprocessing.joblib` | RiskAgent (accident risk) |
| `vehicle_health_model.joblib` / `maintenance_cost_model.joblib` | System B fleet health / cost |

Agents fall back to documented deterministic heuristics if an artifact is missing.

---

## Architecture

```
                       ┌──────────────── TwinOrchestrator ────────────────┐
                       │ build_initial_state() → poll live + infer → state │
                       │ simulate(scenario)    → deep-clone, mutate, score │
                       └───────────────────────────────────────────────────┘
  WeatherAgent     TrafficAgent      RiskAgent        LiveTrafficAgent       MobilityAgent
  (Open-Meteo)     (XGBoost/heur)    (RF/heur)        (Mappls→TomTom→model)  (UMI scoring)
       └───────────────┴──────── RoadState (Pydantic v2) ───────┴─────────────────┘

  System B:  Airtable (Vehicles + Usage Logs) → VehicleRepository → enriched fleet
             vision/  YOLO (ultralytics) + EasyOCR + VAHAN lookup → live ANPR
```

The **dashboard layer** (`src/dashboard/`) is the only part that talks to Streamlit;
it imports the existing System A and System B modules unchanged.

```
college_project/
├── app.py                          # entry point — 6 tabs, loads data once
├── configs/config.yaml             # city + 25 corridors + endpoints + TTLs
├── models/                         # trained joblib artifacts
├── src/
│   ├── config.py                   # typed YAML config + secret resolution
│   ├── twin/                       # road_state, scoring, orchestrator
│   ├── agents/                     # weather / traffic / risk / mobility / live_traffic
│   ├── data/road_network.py        # OSMnx + folium
│   └── dashboard/                  # ← the UI layer
│       ├── components.py           # COLORS, theme, KPI cards, compliance banner
│       ├── data_loaders.py         # all caching (cache_resource / cache_data)
│       ├── overview_tab.py         # KPIs + corridor grid + camera
│       ├── twin_tab.py             # map + radar
│       ├── simulator_tab.py        # what-if scenarios
│       ├── fleet_tab.py            # vehicle register table
│       ├── register_tab.py         # Airtable form embeds
│       ├── vehicle_tab.py          # per-vehicle analytics (+ dialog)
│       └── camera.py               # live ANPR (upload / snapshot / WebRTC)
├── system_b/                       # fleet platform (Airtable, ML, vision)
│   ├── core/ data/ ml/ vision/
└── tests/
```

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `UnserializableReturnValueError: Can't pickle RoadState` | Streamlit reloaded the module so the cached class identity drifted. The live state is cached with **`@st.cache_resource`** (no pickling) — already fixed; restart `streamlit run app.py`. |
| `navigator.mediaDevices is undefined / not loaded securely` | Camera needs a **secure origin**. Open `http://localhost:8501`, or use the camera's **Upload image** mode (works on any origin). |
| `Mappls auth failed (HTTP 401)` | Invalid/expired Mappls key — congestion falls back to TomTom/model automatically. |
| Twin map shows straight lines | `osmnx` not installed — `pip install osmnx` for real road geometry. |
| Fleet shows "demo data" | No Airtable token — set `AIRTABLE_API_KEY` in `.env`. |

---

## Tests

```bash
pytest
```

Covers immutability (`model_copy(deep=True)` never mutates the original), the
UMI / BPR / weather formulas, and the `LiveTrafficAgent` fallback chain.

---

## Tech stack

Streamlit · Pydantic v2 · XGBoost / scikit-learn · Folium + streamlit-folium · Plotly ·
Ultralytics YOLO · EasyOCR · streamlit-webrtc · Airtable · OSMnx.
