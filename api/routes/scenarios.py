"""Scenario simulation endpoint."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from api.routes.auth import require_role
from src.agents.live_traffic_agent import LiveTrafficAgent
from src.agents.mobility_agent import MobilityAgent
from src.agents.risk_agent import RiskAgent
from src.agents.traffic_agent import TrafficAgent
from src.agents.weather_agent import WeatherAgent
from src.config import load_config, get_secret
from src.twin.model_registry import ModelRegistry
from src.twin.twin_orchestrator import Scenario, TwinOrchestrator

router = APIRouter()

_orchestrator: TwinOrchestrator | None = None


def _get_orch() -> TwinOrchestrator:
    global _orchestrator
    if _orchestrator is None:
        cfg = load_config()
        registry = ModelRegistry(cfg.models).load()
        traffic = TrafficAgent(registry.traffic_model, registry.traffic_preprocessing)
        risk = RiskAgent(registry.risk_model, registry.risk_preprocessing)
        mobility = MobilityAgent(cfg.mobility_weights)
        weather = WeatherAgent(cfg.endpoints.open_meteo_current, cfg.cache.request_timeout_s)
        live = LiveTrafficAgent(
            mappls_route_eta_url=cfg.endpoints.mappls_route_eta,
            tomtom_flow_url=cfg.endpoints.tomtom_flow,
            tomtom_incidents_url=cfg.endpoints.tomtom_incidents,
            mappls_key=get_secret("MAPPLS_API_KEY"),
            tomtom_key=get_secret("TOMTOM_API_KEY"),
            timeout_s=cfg.cache.request_timeout_s,
        )
        _orchestrator = TwinOrchestrator(cfg, weather, traffic, risk, mobility, live)
    return _orchestrator


class ScenarioRequest(BaseModel):
    extra_rain_mm: float = Field(0.0, ge=0.0, description="Rain to add, mm")
    temperature_delta_c: float = Field(0.0, description="Temperature offset")
    volume_multiplier: float = Field(1.0, gt=0.0, description="Volume scale factor")
    at_hour: int | None = Field(None, ge=0, le=23, description="Hour to simulate")
    closed_corridor_ids: list[str] = Field(default_factory=list, description="Corridors to close")


@router.post("")
async def run_scenario(
    req: ScenarioRequest,
    user: dict[str, Any] = Depends(require_role("admin", "operator")),
) -> dict[str, object]:
    orch = _get_orch()
    base = orch.build_initial_state()
    scenario = Scenario(
        label="api-scenario",
        extra_rain_mm=req.extra_rain_mm,
        temperature_delta_c=req.temperature_delta_c,
        volume_multiplier=req.volume_multiplier,
        at_hour=req.at_hour,
        closed_corridor_ids=req.closed_corridor_ids,
    )
    future = orch.simulate(base, scenario)
    network_umi = future.network_umi
    corridors = [
        {
            "id": c.id,
            "name": c.name,
            "umi": c.umi,
            "congestion_ratio": c.effective_congestion_ratio,
            "risk_score": c.risk_score,
            "risk_level": c.risk_level,
        }
        for c in future.corridors
    ]
    baselines = [
        {
            "id": c.id,
            "umi": c.umi,
        }
        for c in base.corridors
    ]
    return {
        "scenario_applied": scenario.model_dump(),
        "network_umi_scenario": network_umi,
        "network_umi_baseline": base.network_umi,
        "delta_umi": round(network_umi - base.network_umi, 2),
        "corridors": corridors,
        "baseline_umi": baselines,
    }
