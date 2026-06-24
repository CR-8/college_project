"""TwinOrchestrator — assembles the agents into a coherent digital-twin state.

``build_initial_state`` polls the live world (weather, congestion, incidents) and runs
model inference to produce the *current* :class:`RoadState`. ``simulate`` answers
what-if questions by cloning that state (deep copy), applying a scenario, and
re-running the deterministic model pipeline on the clone — the observed state is never
mutated.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

from pydantic import BaseModel, Field

from src.agents.live_traffic_agent import LiveTrafficAgent
from src.agents.mobility_agent import MobilityAgent
from src.agents.risk_agent import RiskAgent
from src.agents.traffic_agent import TrafficAgent
from src.agents.weather_agent import WeatherAgent
from src.config import AppConfig
from src.twin.road_state import CorridorState, IncidentMarker, RoadState

logger = logging.getLogger(__name__)


class Scenario(BaseModel):
    """A what-if scenario applied by :meth:`TwinOrchestrator.simulate`.

    All fields are optional deltas/overrides on top of the base state.
    """

    label: str = Field("scenario", description="Human-readable scenario name.")
    extra_rain_mm: float = Field(0.0, ge=0.0, description="Rain added to base weather.")
    temperature_delta_c: float = Field(0.0, description="Temperature offset, deg C.")
    volume_multiplier: float = Field(
        1.0, gt=0.0, description="Scale applied to predicted volume per corridor."
    )
    at_hour: int | None = Field(
        None, ge=0, le=23, description="Override hour-of-day for time features."
    )
    closed_corridor_ids: list[str] = Field(
        default_factory=list, description="Corridors treated as closed (max congestion)."
    )


class TwinOrchestrator:
    """Builds and simulates :class:`RoadState` from the domain agents."""

    def __init__(
        self,
        config: AppConfig,
        weather_agent: WeatherAgent,
        traffic_agent: TrafficAgent,
        risk_agent: RiskAgent,
        mobility_agent: MobilityAgent,
        live_traffic_agent: LiveTrafficAgent,
    ) -> None:
        """Wire the orchestrator to its config and agents.

        Args:
            config: Parsed application configuration.
            weather_agent: Weather source.
            traffic_agent: Predicted-volume model wrapper.
            risk_agent: Risk model wrapper.
            mobility_agent: UMI scorer.
            live_traffic_agent: Live congestion + incidents source.
        """
        self._config = config
        self._weather = weather_agent
        self._traffic = traffic_agent
        self._risk = risk_agent
        self._mobility = mobility_agent
        self._live = live_traffic_agent

    # ------------------------------------------------------------------ #
    # Build the observed/current state
    # ------------------------------------------------------------------ #
    def build_initial_state(self, when: datetime | None = None) -> RoadState:
        """Poll live sources + run inference to build the current twin state.

        Live congestion (Mappls → TomTom) is fetched in parallel across all corridors
        to avoid the serial API-call bottleneck. Weather and incidents are fetched
        once up front.
        """
        when = when or datetime.now(timezone.utc)
        city = self._config.city

        weather = self._weather.fetch(city.center.lat, city.center.lon)
        incidents = self._live.get_incidents(
            (
                city.bbox.min_lon,
                city.bbox.min_lat,
                city.bbox.max_lon,
                city.bbox.max_lat,
            )
        )

        # Step 1 — build corridor shells + predicted picture (fast, serial).
        corridors: list[CorridorState] = []
        for cfg in self._config.corridors:
            corridor = CorridorState(
                id=cfg.id,
                name=cfg.name,
                center_lat=cfg.center.lat,
                center_lon=cfg.center.lon,
                start_lat=cfg.start.lat if cfg.start else None,
                start_lon=cfg.start.lon if cfg.start else None,
                end_lat=cfg.end.lat if cfg.end else None,
                end_lon=cfg.end.lon if cfg.end else None,
                length_km=cfg.length_km,
                free_flow_speed_kmh=cfg.free_flow_speed_kmh,
                capacity_vph=cfg.capacity_vph,
            )
            volume = self._traffic.predict_volume(corridor, weather, when)
            corridor.predicted_volume = volume
            corridor.predicted_congestion_ratio = (
                self._traffic.predicted_congestion_ratio(corridor, volume)
            )
            corridors.append(corridor)

        # Step 2 — fetch live congestion in parallel (I/O-bound).
        with ThreadPoolExecutor(max_workers=14) as pool:
            fut_map = {
                pool.submit(self._live.get_congestion, c, c.predicted_volume): c
                for c in corridors
            }
            for future in as_completed(fut_map):
                cor = fut_map[future]
                try:
                    live = future.result()
                    cor.observed_congestion_ratio = live.congestion_ratio
                    cor.live_duration_s = live.live_duration_s
                    cor.free_flow_duration_s = live.free_flow_duration_s
                    cor.traffic_source = live.source
                except Exception as exc:
                    logger.warning("Live congestion failed for %s (%s)", cor.id, exc)
                    cor.observed_congestion_ratio = cor.predicted_congestion_ratio
                    cor.traffic_source = "model_fallback"

        # Step 3 — risk + incidents (fast, serial).
        for corridor in corridors:
            score, level = self._risk.predict_risk(
                corridor, weather, corridor.predicted_volume,
                corridor.effective_congestion_ratio, when,
            )
            corridor.risk_score = score
            corridor.risk_level = level
            corridor.incidents = self._incidents_near(corridor, incidents)

        state = RoadState(
            timestamp=when,
            city=city.name,
            scenario_label="baseline",
            weather=weather,
            corridors=corridors,
        )
        return self._mobility.score_state(state)

    # ------------------------------------------------------------------ #
    # Simulate a what-if future
    # ------------------------------------------------------------------ #
    def simulate(self, base_state: RoadState, scenario: Scenario) -> RoadState:
        """Return a future state for ``scenario``, leaving ``base_state`` untouched.

        Clones ``base_state`` deeply, applies the scenario to the clone, then
        re-runs the deterministic model pipeline (no live API calls — a simulated
        future has no live feed). Risk and UMI are recomputed.

        Args:
            base_state: The current observed state to branch from.
            scenario: The what-if changes to apply.

        Returns:
            A new, independent :class:`RoadState`.
        """
        future = base_state.clone_with_changes(scenario_label=scenario.label)

        # Apply weather deltas to the clone.
        future.weather.precipitation_mm = max(
            0.0, future.weather.precipitation_mm + scenario.extra_rain_mm
        )
        future.weather.temperature_c += scenario.temperature_delta_c

        when = future.timestamp
        if scenario.at_hour is not None:
            when = when.replace(hour=scenario.at_hour)
            future.timestamp = when

        for corridor in future.corridors:
            if corridor.id in scenario.closed_corridor_ids:
                # Closure: model as a fully saturated corridor.
                corridor.predicted_volume = corridor.capacity_vph
                corridor.predicted_congestion_ratio = 10.0
                corridor.observed_congestion_ratio = 10.0
                corridor.traffic_source = "simulated_closure"
            else:
                volume = self._traffic.predict_volume(corridor, future.weather, when)
                volume *= scenario.volume_multiplier
                volume = min(volume, corridor.capacity_vph * 1.3)
                ratio = self._traffic.predicted_congestion_ratio(corridor, volume)
                corridor.predicted_volume = volume
                corridor.predicted_congestion_ratio = ratio
                # Simulated futures have no live feed: observed mirrors predicted.
                corridor.observed_congestion_ratio = ratio
                corridor.traffic_source = "simulated"

            score, level = self._risk.predict_risk(
                corridor,
                future.weather,
                corridor.predicted_volume,
                corridor.effective_congestion_ratio,
                when,
            )
            corridor.risk_score = score
            corridor.risk_level = level

        return self._mobility.score_state(future)

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _incidents_near(
        corridor: CorridorState,
        incidents: list[IncidentMarker],
        radius_deg: float = 0.025,
    ) -> list[IncidentMarker]:
        """Return incidents within a small lat/lon box around the corridor center.

        ~0.025 deg ≈ 2.7 km, a coarse but cheap proximity filter for marker grouping.
        """
        return [
            inc
            for inc in incidents
            if abs(inc.lat - corridor.center_lat) <= radius_deg
            and abs(inc.lon - corridor.center_lon) <= radius_deg
        ]
