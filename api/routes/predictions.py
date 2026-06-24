"""Traffic prediction endpoints."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, Query

from api.routes.auth import get_current_user
from src.agents.traffic_agent import TrafficAgent
from src.agents.weather_agent import WeatherAgent
from src.config import load_config, get_secret
from src.twin.model_registry import ModelRegistry

router = APIRouter()

_agent_cache: dict[str, Any] = {}


def _get_agents() -> tuple[TrafficAgent, WeatherAgent]:
    if "traffic" not in _agent_cache:
        cfg = load_config()
        registry = ModelRegistry(cfg.models).load()
        traffic = TrafficAgent(registry.traffic_model, registry.traffic_preprocessing)
        weather = WeatherAgent(cfg.endpoints.open_meteo_current, cfg.cache.request_timeout_s)
        _agent_cache["traffic"] = traffic
        _agent_cache["weather"] = weather
    return _agent_cache["traffic"], _agent_cache["weather"]


@router.get("")
async def get_predictions(
    corridor_id: str | None = Query(None, description="Filter by corridor ID"),
    user: dict[str, Any] = Depends(get_current_user),
) -> list[dict[str, object]]:
    cfg = load_config()
    traffic, weather = _get_agents()
    when = datetime.now(timezone.utc)
    w = weather.fetch(cfg.city.center.lat, cfg.city.center.lon)

    results = []
    for c in cfg.corridors:
        if corridor_id and c.id != corridor_id:
            continue
        corridor_state = _make_state(c)
        vol = traffic.predict_volume(corridor_state, w, when)
        ratio = traffic.predicted_congestion_ratio(corridor_state, vol)
        results.append({
            "corridor_id": c.id,
            "corridor_name": c.name,
            "predicted_volume_vph": round(vol, 1),
            "predicted_congestion_ratio": round(ratio, 3),
            "model_used": traffic.uses_model,
            "timestamp": when.isoformat(),
        })
    return results


def _make_state(cfg_corridor: Any) -> Any:
    """Build a minimal CorridorState from config for model inference."""
    from src.twin.road_state import CorridorState
    return CorridorState(
        id=cfg_corridor.id, name=cfg_corridor.name,
        center_lat=cfg_corridor.center.lat, center_lon=cfg_corridor.center.lon,
        length_km=cfg_corridor.length_km,
        free_flow_speed_kmh=cfg_corridor.free_flow_speed_kmh,
        capacity_vph=cfg_corridor.capacity_vph,
    )
