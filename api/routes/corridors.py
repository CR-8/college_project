"""Corridor endpoints — list and detail corridors."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from api.routes.auth import get_current_user
from src.config import CorridorConfig, load_config

router = APIRouter()


@router.get("")
async def list_corridors(user: dict[str, Any] = Depends(get_current_user)) -> list[dict[str, object]]:
    cfg = load_config()
    return [
        {
            "id": c.id,
            "name": c.name,
            "center": {"lat": c.center.lat, "lon": c.center.lon},
            "length_km": c.length_km,
            "free_flow_speed_kmh": c.free_flow_speed_kmh,
            "capacity_vph": c.capacity_vph,
        }
        for c in cfg.corridors
    ]


@router.get("/{corridor_id}")
async def get_corridor(
    corridor_id: str, user: dict[str, Any] = Depends(get_current_user)
) -> dict[str, object]:
    cfg = load_config()
    for c in cfg.corridors:
        if c.id == corridor_id:
            return {
                "id": c.id,
                "name": c.name,
                "center": {"lat": c.center.lat, "lon": c.center.lon},
                "start": {"lat": c.start.lat, "lon": c.start.lon} if c.start else None,
                "end": {"lat": c.end.lat, "lon": c.end.lon} if c.end else None,
                "length_km": c.length_km,
                "free_flow_speed_kmh": c.free_flow_speed_kmh,
                "capacity_vph": c.capacity_vph,
            }
    raise HTTPException(status_code=404, detail=f"Corridor {corridor_id!r} not found")
