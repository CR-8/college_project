# Problem Statement

## The Problem

Bengaluru, India's IT capital, suffers from some of the worst traffic congestion globally. The 2023 TomTom Traffic Index ranked Bengaluru as the **second-most congested city in the world**, with commuters spending an average of **132 hours per year in peak-hour congestion**. Key issues include:

1. **Fragmented data sources** — Weather, traffic, incidents, and fleet compliance data exist in isolated silos with no unified view.
2. **No predictive capability** — City planners and fleet operators react to congestion rather than forecasting it.
3. **No simulation capability** — The impact of weather events, corridor closures, or volume changes cannot be quickly modeled.
4. **Manual fleet compliance** — Vehicle registration, insurance, PUC, and fitness expiry tracking is done manually or spread across multiple systems.

## Why This Matters

- **Economic cost:** Bengaluru loses an estimated ₹40,000+ crore annually due to traffic congestion (fuel wastage, lost productivity, health costs).
- **Safety:** Road accidents in India claim over 150,000 lives annually. Real-time risk assessment could enable preventive measures.
- **Fleet efficiency:** Commercial fleets operating in Bengaluru lack centralized compliance and health monitoring, leading to fines, accidents, and downtime.

## Proposed Solution

CityTwin — a digital twin of Bengaluru's road corridors that:

- Fuses live weather, traffic, and incident data into a unified state model
- Applies ML models for traffic volume and accident risk prediction
- Enables what-if scenario simulation (rain, closures, volume changes)
- Provides fleet intelligence (compliance tracking, health prediction, maintenance cost estimation)
- Surfaces everything through an interactive dashboard and REST API

## Scope

**In scope:**
- 12 major Bengaluru road corridors (ORR, Hosur Rd, Mysore Rd, etc.)
- Live weather (Open-Meteo) and congestion (Mappls → TomTom → ML fallback)
- ML-based traffic volume and risk prediction
- Fleet compliance and health monitoring (Airtable-backed)
- What-if scenario simulation
- REST API + Streamlit dashboard

**Out of scope:**
- Live video processing (ANPR, accident detection from cameras)
- GPS-based real-time vehicle tracking
- Multi-city deployment
- Public-facing commuter app
