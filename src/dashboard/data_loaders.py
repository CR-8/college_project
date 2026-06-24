"""Centralised data access for the 4-tab CityTwin dashboard.

Every external call (ML models, live traffic/weather APIs, Airtable) is funnelled
through this module — no tab makes a raw API call or reads a model file directly.
Two cache tiers:

* ``@st.cache_resource`` — process-lifetime objects: parsed config, the loaded ML
  registry, the wired :class:`TwinOrchestrator`, OSMnx road graphs, the System B
  config/registry.
* ``@st.cache_data(ttl=…)`` — live/derived data: the polled :class:`RoadState` and
  the fleet snapshot. Each live loader returns a small envelope
  (``{"data"/"vehicles", "fetched_at", "source", "error"}``) so a tab can show a
  "Last updated" caption and degrade gracefully instead of surfacing a traceback.

The dashboard focuses on the first :data:`DASHBOARD_CORRIDOR_COUNT` corridors from
``configs/config.yaml`` (the spec's three Bengaluru corridors); the orchestrator is
wired against that trimmed set so live polling stays light.
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import streamlit as st

from src.agents.live_traffic_agent import LiveTrafficAgent
from src.agents.mobility_agent import MobilityAgent
from src.agents.risk_agent import RiskAgent
from src.agents.traffic_agent import TrafficAgent
from src.agents.weather_agent import WeatherAgent
from src.config import AppConfig, get_secret, load_config
from src.twin.model_registry import ModelRegistry
from src.twin.road_state import (
    CorridorState,
    IncidentMarker,
    RoadState,
    WeatherState,
)
from src.twin.twin_orchestrator import Scenario, TwinOrchestrator

logger = logging.getLogger(__name__)

# How many corridors the dashboard surfaces.
DASHBOARD_CORRIDOR_COUNT = 25


# --------------------------------------------------------------------------- #
# Secrets bridge (Streamlit Cloud → os.environ so the env-based agents see them)
# --------------------------------------------------------------------------- #
def hydrate_secrets_into_env() -> None:
    """Copy ``st.secrets`` into ``os.environ`` (without overriding existing vars).

    The backend agents resolve keys from ``os.environ``; on Streamlit Cloud the keys
    live in ``st.secrets``. Bridging them here lets the existing agents pick the keys
    up unchanged. A missing/unconfigured secrets store is a no-op.
    """
    try:
        for key in st.secrets.keys():  # type: ignore[attr-defined]
            value = st.secrets[key]
            if isinstance(value, (str, int, float)) and key not in os.environ:
                os.environ[key] = str(value)
    except Exception:  # noqa: BLE001 — no secrets.toml present locally.
        pass


# --------------------------------------------------------------------------- #
# Tier 1 — cache_resource (heavy, process-lifetime)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def load_app_config() -> AppConfig:
    """Parse and validate ``configs/config.yaml`` (full corridor list)."""
    return load_config()


@st.cache_resource(show_spinner="Loading ML models…")
def load_models() -> ModelRegistry:
    """Load the XGBoost traffic + RandomForest risk artifacts (heuristic if absent)."""
    return ModelRegistry(load_app_config().models).load()


@st.cache_resource(show_spinner="Wiring digital twin…")
def build_twin() -> dict[str, Any]:
    """Build and cache the orchestrator + agents, trimmed to the featured corridors.

    Returns:
        ``{"config", "registry", "orchestrator", "traffic", "risk", "mobility"}``.
        ``config`` here is the trimmed config the orchestrator is wired against.
    """
    full = load_app_config()
    config = full
    if DASHBOARD_CORRIDOR_COUNT and len(full.corridors) > DASHBOARD_CORRIDOR_COUNT:
        config = full.model_copy(
            update={"corridors": full.corridors[:DASHBOARD_CORRIDOR_COUNT]}
        )

    registry = load_models()
    traffic = TrafficAgent(registry.traffic_model, registry.traffic_preprocessing)
    risk = RiskAgent(registry.risk_model, registry.risk_preprocessing)
    mobility = MobilityAgent(config.mobility_weights)
    orchestrator = TwinOrchestrator(
        config=config,
        weather_agent=WeatherAgent(
            config.endpoints.open_meteo_current, config.cache.request_timeout_s
        ),
        traffic_agent=traffic,
        risk_agent=risk,
        mobility_agent=mobility,
        live_traffic_agent=LiveTrafficAgent(
            mappls_route_eta_url=config.endpoints.mappls_route_eta,
            tomtom_flow_url=config.endpoints.tomtom_flow,
            tomtom_incidents_url=config.endpoints.tomtom_incidents,
            mappls_key=get_secret("MAPPLS_API_KEY"),
            tomtom_key=get_secret("TOMTOM_API_KEY"),
            timeout_s=config.cache.request_timeout_s,
        ),
    )
    return {
        "config": config,
        "registry": registry,
        "orchestrator": orchestrator,
        "traffic": traffic,
        "risk": risk,
        "mobility": mobility,
    }


@st.cache_resource(show_spinner=False)
def load_road_graph(corridor_id: str) -> Any | None:
    """Load (and cache) the OSMnx drive graph for one corridor, or ``None``.

    OSMnx is optional and makes an Overpass network call; absence degrades the Twin
    map to straight start→end corridor lines.
    """
    try:
        from src.data.road_network import load_corridor_graph  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        logger.info("road_network import failed: %s", exc)
        return None
    config = load_app_config()
    cfg = next((c for c in config.corridors if c.id == corridor_id), None)
    if cfg is None:
        return None
    return load_corridor_graph(cfg)


# --------------------------------------------------------------------------- #
# System B (fleet) resources
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def load_systemb_config() -> Any:
    """Parse and validate the System B config (``system_b/configs/config.yaml``)."""
    from system_b.config import load_config as load_b_config  # noqa: PLC0415

    return load_b_config()


@st.cache_resource(show_spinner=False)
def load_fleet_registry() -> Any | None:
    """Load the System B model registry (health classifier + maintenance regressor)."""
    try:
        from system_b.ml.registry import ModelRegistryB  # noqa: PLC0415

        return ModelRegistryB(load_systemb_config().models).load()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Fleet model registry load failed: %s", exc)
        return None


def airtable_configured() -> bool:
    """True if an Airtable token is resolvable (else the fleet uses demo data)."""
    try:
        from system_b.config import get_airtable_token  # noqa: PLC0415

        return get_airtable_token() is not None
    except Exception:  # noqa: BLE001
        return False


# --------------------------------------------------------------------------- #
# Tier 2 — cache_data (live + derived)
# --------------------------------------------------------------------------- #
def _run_with_timeout(fn: Any, timeout_s: int, default: Any = None) -> Any:
    """Run ``fn`` with a hard timeout so a slow API never freezes the UI."""
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        return pool.submit(fn).result(timeout=timeout_s)
    except FuturesTimeout:
        logger.warning("Loader timed out after %ds", timeout_s)
        return default
    except Exception as exc:  # noqa: BLE001
        logger.warning("Loader failed: %s", exc)
        return default
    finally:
        pool.shutdown(wait=False)


def _static_state(twin: dict[str, Any]) -> RoadState:
    """Model-only baseline state (no live polling) — the always-available fallback."""
    config: AppConfig = twin["config"]
    orch: TwinOrchestrator = twin["orchestrator"]
    base = RoadState(
        timestamp=datetime.now(timezone.utc),
        city=config.city.name,
        weather=WeatherState(
            temperature_c=27.0, precipitation_mm=0.0, condition="model baseline"
        ),
    )
    for cfg in config.corridors:
        corridor = CorridorState(
            id=cfg.id, name=cfg.name,
            center_lat=cfg.center.lat, center_lon=cfg.center.lon,
            start_lat=cfg.start.lat if cfg.start else None,
            start_lon=cfg.start.lon if cfg.start else None,
            end_lat=cfg.end.lat if cfg.end else None,
            end_lon=cfg.end.lon if cfg.end else None,
            length_km=cfg.length_km, free_flow_speed_kmh=cfg.free_flow_speed_kmh,
            capacity_vph=cfg.capacity_vph,
        )
        vol = orch._traffic.predict_volume(corridor, base.weather, base.timestamp)  # noqa: SLF001
        corridor.predicted_volume = vol
        corridor.predicted_congestion_ratio = orch._traffic.predicted_congestion_ratio(  # noqa: SLF001
            corridor, vol
        )
        corridor.observed_congestion_ratio = corridor.predicted_congestion_ratio
        corridor.traffic_source = "model_fallback"
        score, level = orch._risk.predict_risk(  # noqa: SLF001
            corridor, base.weather, vol, corridor.effective_congestion_ratio, base.timestamp
        )
        corridor.risk_score, corridor.risk_level = score, level
        base.corridors.append(corridor)
    return orch._mobility.score_state(base)  # noqa: SLF001


@st.cache_resource(ttl=120, show_spinner="Polling live traffic…")
def get_live_state(_poll_timeout_s: int = 16) -> dict[str, Any]:
    """Poll live weather/congestion/incidents → current :class:`RoadState`.

    Cached for 120 s with ``cache_resource`` (NOT ``cache_data``): the result holds a
    pydantic ``RoadState`` and ``cache_data`` would try to pickle it, which Streamlit's
    cache rejects. ``cache_resource`` stores the object by reference instead. On
    timeout/failure it falls back to a model-only baseline and flags ``error``.

    Returns:
        ``{"data": RoadState, "fetched_at": datetime, "source": str, "error": str|None}``.
    """
    twin = build_twin()
    orch: TwinOrchestrator = twin["orchestrator"]
    error: str | None = None
    state = _run_with_timeout(orch.build_initial_state, _poll_timeout_s, default=None)
    if state is None:
        error = "Live poll timed out — showing model baseline."
        state = _static_state(twin)
        source = "model_baseline"
    else:
        sources = {c.traffic_source for c in state.corridors}
        source = "live" if sources & {"mappls", "tomtom_flow"} else "model_fallback"
    return {
        "data": state,
        "fetched_at": datetime.now(timezone.utc),
        "source": source,
        "error": error,
    }


@st.cache_data(ttl=300, show_spinner="Loading fleet…")
def load_fleet(_n_synthetic: int = 120) -> dict[str, Any]:
    """Load the cleaned, enriched fleet snapshot (Airtable → synthetic fallback).

    Returns:
        ``{"vehicles": DataFrame, "usage": DataFrame, "source": str, "note": str,
        "fetched_at": datetime, "error": str|None}``.
    """
    error: str | None = None
    try:
        from system_b.config import get_airtable_token  # noqa: PLC0415
        from system_b.data.airtable_client import AirtableClient  # noqa: PLC0415
        from system_b.data.repository import VehicleRepository  # noqa: PLC0415

        b_config = load_systemb_config()
        token = get_airtable_token()
        client = (
            AirtableClient(
                base_id=b_config.airtable.base_id, token=token,
                api_url=b_config.airtable.api_url, timeout_s=b_config.airtable.timeout_s,
                page_size=b_config.airtable.page_size,
            )
            if token else None
        )
        repo = VehicleRepository(b_config, client)
        dataset = repo.load(allow_synthetic=True, n_synthetic=_n_synthetic)
        vehicles = _attach_fleet_predictions(dataset.vehicles)
        return {
            "vehicles": vehicles, "usage": dataset.usage, "source": dataset.source,
            "note": dataset.note, "fetched_at": datetime.now(timezone.utc), "error": None,
        }
    except Exception as exc:  # noqa: BLE001 — last-resort synthetic so the tab still renders.
        logger.warning("Fleet load failed (%s); generating demo fleet", exc)
        error = str(exc)
        try:
            from system_b.data.synthetic import generate_fleet  # noqa: PLC0415

            fleet = generate_fleet(_n_synthetic)
            return {
                "vehicles": _attach_fleet_predictions(fleet["vehicles"]),
                "usage": fleet["usage"], "source": "synthetic",
                "note": "fallback demo fleet", "fetched_at": datetime.now(timezone.utc),
                "error": error,
            }
        except Exception as exc2:  # noqa: BLE001
            logger.error("Demo fleet generation failed: %s", exc2)
            return {
                "vehicles": pd.DataFrame(), "usage": pd.DataFrame(), "source": "none",
                "note": "", "fetched_at": datetime.now(timezone.utc), "error": str(exc2),
            }


def _attach_fleet_predictions(vehicles: pd.DataFrame) -> pd.DataFrame:
    """Join ML health labels + maintenance-cost predictions onto the vehicles frame.

    Falls back silently to the rule-based ``health_status`` already present when no
    model is loaded. Adds ``ml_health_status`` and ``ml_maintenance_cost``.
    """
    if vehicles is None or vehicles.empty:
        return vehicles
    out = vehicles.copy()
    registry = load_fleet_registry()
    out["ml_health_status"] = out.get("health_status")
    out["ml_maintenance_cost"] = pd.NA
    if registry is None:
        return out
    try:
        from system_b.ml.features import (  # noqa: PLC0415
            HEALTH_CATEGORICAL, HEALTH_FEATURES, HEALTH_NUMERIC,
            MAINTENANCE_CATEGORICAL, MAINTENANCE_FEATURES, MAINTENANCE_NUMERIC,
            coerce_categorical, coerce_numeric,
        )

        if getattr(registry, "has_health_model", False):
            hf = coerce_categorical(coerce_numeric(out, HEALTH_NUMERIC), HEALTH_CATEGORICAL)
            out["ml_health_status"] = registry.predict_health(hf[HEALTH_FEATURES])
        if getattr(registry, "has_maintenance_model", False):
            mf = coerce_categorical(coerce_numeric(out, MAINTENANCE_NUMERIC), MAINTENANCE_CATEGORICAL)
            out["ml_maintenance_cost"] = registry.predict_maintenance_cost(mf[MAINTENANCE_FEATURES])
    except Exception as exc:  # noqa: BLE001 — keep the rule-based labels.
        logger.warning("Fleet ML prediction failed: %s", exc)
    return out


# --------------------------------------------------------------------------- #
# Simulation + small shared helpers
# --------------------------------------------------------------------------- #
def run_simulation(base_state: RoadState, scenario: Scenario) -> RoadState:
    """Run a what-if scenario on the twin (clones ``base_state``; never mutates it)."""
    return build_twin()["orchestrator"].simulate(base_state, scenario)


def featured_corridor_ids(state: RoadState) -> list[str]:
    """Corridor ids present in a state (already the featured set, in order)."""
    return [c.id for c in state.corridors]


def collect_incidents(state: RoadState) -> list[IncidentMarker]:
    """Return the unique live incident markers across all corridors in a state."""
    seen: set[str] = set()
    out: list[IncidentMarker] = []
    for corridor in state.corridors:
        for inc in corridor.incidents:
            if inc.id in seen:
                continue
            seen.add(inc.id)
            out.append(inc)
    return out
