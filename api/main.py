"""FastAPI application — serves the CityTwin digital twin as a REST API.

Endpoints:
    GET  /health          — Health check
    GET  /metrics         — Prometheus-format metrics
    GET  /corridors       — List corridors
    GET  /corridors/{id}  — Single corridor detail
    GET  /predictions     — Traffic volume predictions
    GET  /risk            — Risk predictions
    POST /scenarios       — Run what-if scenario
    GET  /fleet           — Fleet overview (System B)
    GET  /fleet/{reg}     — Single vehicle detail (System B)
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from api.routes.auth import router as auth_router
from api.routes.corridors import router as corridors_router
from api.routes.fleet import router as fleet_router
from api.routes.predictions import router as predictions_router
from api.routes.risk import router as risk_router
from api.routes.scenarios import router as scenarios_router
from src.config import load_config

app = FastAPI(
    title="CityTwin API",
    description="REST API for the CityTwin digital twin of Bengaluru road corridors",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Startup timestamp
_start_time = time.time()

app.include_router(auth_router, prefix="/auth", tags=["auth"])
app.include_router(corridors_router, prefix="/corridors", tags=["corridors"])
app.include_router(predictions_router, prefix="/predictions", tags=["predictions"])
app.include_router(risk_router, prefix="/risk", tags=["risk"])
app.include_router(scenarios_router, prefix="/scenarios", tags=["scenarios"])
app.include_router(fleet_router, prefix="/fleet", tags=["fleet"])


@app.get("/health")
async def health() -> dict[str, object]:
    return {
        "status": "ok",
        "version": "2.0.0",
        "uptime_seconds": int(time.time() - _start_time),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/metrics")
async def metrics() -> dict[str, object]:
    cfg = load_config()
    return {
        "corridors": len(cfg.corridors),
        "city": cfg.city.name,
        "uptime_seconds": int(time.time() - _start_time),
        "models_configured": bool(cfg.models.traffic_model_path),
    }
