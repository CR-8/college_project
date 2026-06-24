"""MobilityAgent — computes the Urban Mobility Index (UMI).

Combines congestion, risk and weather into a single 0-100 score per corridor and a
network-wide average. Pure deterministic scoring (see :mod:`src.twin.scoring`).
"""

from __future__ import annotations

from src.twin.road_state import RoadState
from src.twin.scoring import (
    MobilityWeights,
    urban_mobility_index,
    weather_penalty,
)


class MobilityAgent:
    """Scores mobility for corridors and the whole network."""

    def __init__(self, weights: MobilityWeights | None = None) -> None:
        """Create the agent.

        Args:
            weights: UMI component weights; defaults to ``MobilityWeights()``.
        """
        self._weights = weights or MobilityWeights()

    def compute_umi(
        self,
        congestion_ratio: float,
        risk_score: float,
        weather_pen: float,
    ) -> float:
        """Compute a single corridor's UMI (0-100). Thin wrapper over the formula."""
        return urban_mobility_index(
            congestion_ratio, risk_score, weather_pen, self._weights
        )

    def score_state(self, state: RoadState) -> RoadState:
        """Populate ``umi`` on every corridor and ``network_umi`` on the state.

        Mutates and returns ``state`` — intended for use while *building* a state.
        Simulation should clone first (see the orchestrator).

        Args:
            state: State whose corridors already have congestion + risk populated.

        Returns:
            The same ``state`` with mobility scores filled in.
        """
        pen = weather_penalty(
            state.weather.precipitation_mm, state.weather.wind_speed_kmh
        )
        for corridor in state.corridors:
            corridor.umi = self.compute_umi(
                corridor.effective_congestion_ratio, corridor.risk_score, pen
            )
        if state.corridors:
            state.network_umi = round(
                sum(c.umi for c in state.corridors) / len(state.corridors), 2
            )
        return state

    def compute_scores(self, state: RoadState) -> dict[str, object]:
        """Return a JSON-friendly mobility summary (used by the chat tool).

        Args:
            state: A scored state.

        Returns:
            Dict with the network UMI and a per-corridor breakdown.
        """
        return {
            "network_umi": state.network_umi,
            "weather_penalty": round(
                weather_penalty(
                    state.weather.precipitation_mm, state.weather.wind_speed_kmh
                ),
                3,
            ),
            "corridors": [
                {
                    "id": c.id,
                    "name": c.name,
                    "umi": c.umi,
                    "congestion_ratio": round(c.effective_congestion_ratio, 3),
                    "risk_score": round(c.risk_score, 3),
                    "risk_level": c.risk_level,
                    "traffic_source": c.traffic_source,
                }
                for c in state.corridors
            ],
        }
