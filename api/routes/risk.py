"""Risk prediction endpoints."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, Query

from api.routes.auth import get_current_user
from api.routes.predictions import _make_state
from src.agents.risk_agent import RiskAgent
from src.agents.traffic_agent import TrafficAgent
from src.agents.weather_agent import WeatherAgent
from src.config import load_config
from src.twin.model_registry import ModelRegistry

router = APIRouter()

_agent_cache: dict[str, Any] = {}


def _get_agents() -> tuple[RiskAgent, TrafficAgent, WeatherAgent]:
    if "risk" not in _agent_cache:
        cfg = load_config()
        registry = ModelRegistry(cfg.models).load()
        risk = RiskAgent(registry.risk_model, registry.risk_preprocessing)
        traffic = TrafficAgent(registry.traffic_model, registry.traffic_preprocessing)
        weather = WeatherAgent(cfg.endpoints.open_meteo_current, cfg.cache.request_timeout_s)
        _agent_cache.update(risk=risk, traffic=traffic, weather=weather)
    return _agent_cache["risk"], _agent_cache["traffic"], _agent_cache["weather"]


@router.get("")
async def get_risk(
    corridor_id: str | None = Query(None, description="Filter by corridor ID"),
    user: dict[str, Any] = Depends(get_current_user),
) -> list[dict[str, object]]:
    cfg = load_config()
    risk, traffic, weather = _get_agents()
    when = datetime.now(timezone.utc)
    w = weather.fetch(cfg.city.center.lat, cfg.city.center.lon)

    results = []
    for c in cfg.corridors:
        if corridor_id and c.id != corridor_id:
            continue
        cs = _make_state(c)
        vol = traffic.predict_volume(cs, w, when)
        ratio = traffic.predicted_congestion_ratio(cs, vol)
        score, level = risk.predict_risk(cs, w, vol, ratio, when)
        results.append({
            "corridor_id": c.id,
            "corridor_name": c.name,
            "risk_score": round(score, 4),
            "risk_level": level,
            "model_used": risk.uses_model,
            "timestamp": when.isoformat(),
        })
    return results
