"""Pydantic v2 state model for the CityTwin digital twin.

``RoadState`` is the single source of truth describing the modelled road network
at one instant. It is deliberately a plain data container: agents read from it and
write derived values onto it, and the simulator clones it (never mutates it).

Immutability discipline
------------------------
Simulation MUST work on ``state.model_copy(deep=True)`` (see
:meth:`RoadState.clone_with_changes`). Callers clone, mutate the clone, and return
the future state — the current/observed state is never changed in place.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


def _utcnow() -> datetime:
    """Return a timezone-aware UTC timestamp (default for new states)."""
    return datetime.now(timezone.utc)


class WeatherState(BaseModel):
    """Observed or forecast weather for the city, as used by the agents."""

    model_config = ConfigDict(validate_assignment=True)

    temperature_c: float = Field(..., description="Air temperature, degrees Celsius.")
    precipitation_mm: float = Field(0.0, ge=0.0, description="Precipitation, mm.")
    wind_speed_kmh: float = Field(0.0, ge=0.0, description="Wind speed, km/h.")
    humidity_pct: float = Field(0.0, ge=0.0, le=100.0, description="Relative humidity, %.")
    weather_code: int = Field(0, description="WMO weather interpretation code.")
    condition: str = Field("clear", description="Human-readable condition label.")
    is_forecast: bool = Field(False, description="True if forecast rather than observed.")


class IncidentMarker(BaseModel):
    """A single live traffic incident (from TomTom) rendered as a map marker."""

    model_config = ConfigDict(validate_assignment=True)

    id: str
    lat: float
    lon: float
    category: str = Field("unknown", description="TomTom iconCategory label.")
    description: str = ""
    severity: int = Field(0, ge=0, description="TomTom magnitudeOfDelay (0-4).")


class CorridorState(BaseModel):
    """Per-corridor traffic / risk / mobility state.

    Carries BOTH the model-predicted picture and the live-observed picture so the
    dashboard can show them side by side:

    * ``predicted_volume`` / ``predicted_congestion_ratio`` — from the XGBoost model.
    * ``observed_congestion_ratio`` — from live Mappls/TomTom polling.
    """

    model_config = ConfigDict(validate_assignment=True)

    # --- Identity / geometry ---
    id: str
    name: str
    center_lat: float
    center_lon: float
    start_lat: float | None = None
    start_lon: float | None = None
    end_lat: float | None = None
    end_lon: float | None = None
    length_km: float = Field(1.0, gt=0.0)
    free_flow_speed_kmh: float = Field(40.0, gt=0.0)
    capacity_vph: float = Field(6000.0, gt=0.0, description="Practical capacity, veh/hour.")

    # --- Predicted (XGBoost) ---
    predicted_volume: float = Field(0.0, ge=0.0, description="Predicted volume, veh/hour.")
    predicted_congestion_ratio: float = Field(
        1.0, ge=1.0, description="Model congestion ratio (1.0 = free flow)."
    )

    # --- Observed (live) ---
    observed_congestion_ratio: float | None = Field(
        None, description="Live travel-time / free-flow ratio (1.0 = free flow)."
    )
    live_duration_s: float | None = None
    free_flow_duration_s: float | None = None
    traffic_source: str = Field(
        "none", description="Which source produced the observed ratio."
    )

    # --- Risk ---
    risk_score: float = Field(0.0, ge=0.0, le=1.0, description="Accident risk probability.")
    risk_level: str = Field("low", description="Bucketed risk label.")

    # --- Mobility ---
    umi: float = Field(0.0, ge=0.0, le=100.0, description="Urban Mobility Index (0-100).")

    # --- Incidents on/near this corridor ---
    incidents: list[IncidentMarker] = Field(default_factory=list)

    @property
    def effective_congestion_ratio(self) -> float:
        """Best available congestion ratio: observed if present, else predicted."""
        return (
            self.observed_congestion_ratio
            if self.observed_congestion_ratio is not None
            else self.predicted_congestion_ratio
        )


class RoadState(BaseModel):
    """Top-level twin state: weather + every modelled corridor at one timestamp."""

    model_config = ConfigDict(validate_assignment=True)

    timestamp: datetime = Field(default_factory=_utcnow)
    city: str = "Bengaluru"
    scenario_label: str = Field("baseline", description="Label for this state/scenario.")
    weather: WeatherState
    corridors: list[CorridorState] = Field(default_factory=list)
    network_umi: float = Field(0.0, ge=0.0, le=100.0, description="Network-wide UMI.")

    def get_corridor(self, corridor_id: str) -> CorridorState:
        """Return the corridor with ``corridor_id`` or raise ``KeyError``."""
        for corridor in self.corridors:
            if corridor.id == corridor_id:
                return corridor
        raise KeyError(f"No corridor with id {corridor_id!r}")

    def clone_with_changes(self, **changes: Any) -> "RoadState":
        """Return a deep copy of this state with top-level fields overridden.

        This is the ONLY supported way to derive a new state. It performs a
        ``model_copy(deep=True)`` so nested ``weather``/``corridors`` objects are
        independent — mutating the returned clone never affects ``self``. Pass
        top-level field overrides as keyword arguments (e.g. ``scenario_label=...``);
        nested changes are applied by mutating the returned clone.

        Args:
            **changes: Top-level ``RoadState`` field overrides.

        Returns:
            An independent deep copy with the requested overrides applied.
        """
        clone = self.model_copy(deep=True)
        for key, value in changes.items():
            setattr(clone, key, value)
        return clone
