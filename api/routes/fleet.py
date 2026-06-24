"""Fleet (System B) endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from api.routes.auth import require_role
from system_b.config import get_airtable_token, load_config as load_b_config
from system_b.data.airtable_client import AirtableClient
from system_b.data.repository import VehicleRepository
from system_b.ml.registry import ModelRegistryB

router = APIRouter()

_cache: dict[str, Any] = {}


def _get_data():
    if "fleet" not in _cache:
        cfg = load_b_config()
        client = AirtableClient(
            base_id=cfg.airtable.base_id,
            token=get_airtable_token(),
            api_url=cfg.airtable.api_url,
            timeout_s=cfg.airtable.timeout_s,
            page_size=cfg.airtable.page_size,
        ) if get_airtable_token() else None
        repo = VehicleRepository(cfg, client)
        ds = repo.load(allow_synthetic=True)
        registry = ModelRegistryB(cfg.models).load()
        _cache["fleet"] = {"dataset": ds, "registry": registry, "config": cfg}
    return _cache["fleet"]


@router.get("")
async def list_fleet(user: dict[str, Any] = Depends(require_role("admin", "operator", "viewer"))) -> dict[str, object]:
    data = _get_data()
    ds = data["dataset"]
    registry = data["registry"]
    if ds.vehicles.empty:
        return {"vehicles": [], "total": 0, "source": ds.source}
    health_counts = ds.vehicles["health_status"].value_counts().to_dict()
    return {
        "total": int(len(ds.vehicles)),
        "source": ds.source,
        "health_distribution": {k: int(v) for k, v in health_counts.items()},
        "ml_active": {"maintenance": registry.has_maintenance_model, "health": registry.has_health_model},
        "vehicles": ds.vehicles[["registration_number", "vehicle_type", "health_status", "manufacturer"]].head(100).to_dict(orient="records"),
    }


@router.get("/{registration_number}")
async def get_vehicle(
    registration_number: str,
    user: dict[str, Any] = Depends(require_role("admin", "operator", "viewer")),
) -> dict[str, object]:
    data = _get_data()
    ds = data["dataset"]
    registry = data["registry"]
    row = ds.vehicles[ds.vehicles["registration_number"] == registration_number]
    if row.empty:
        raise HTTPException(status_code=404, detail=f"Vehicle {registration_number!r} not found")
    veh = row.iloc[0].to_dict()
    # Add ML predictions when available
    if registry.has_maintenance_model:
        from system_b.ml.features import feature_row_from_vehicle
        try:
            feat = feature_row_from_vehicle(veh, kind="maintenance")
            veh["ml_maintenance_cost"] = float(registry.predict_maintenance_cost(feat)[0])
        except Exception:
            pass
    return {k: v for k, v in veh.items() if not pd.isna(v) if False}
    import pandas as pd
    return {k: (v if not (isinstance(v, float) and pd.isna(v)) else None) for k, v in veh.items()}
