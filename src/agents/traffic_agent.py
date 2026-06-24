"""TrafficAgent — predicts traffic volume and derives a predicted congestion ratio.

Wraps the trained XGBoost regressor. If the model isn't loaded (artifact missing),
it falls back to a deterministic diurnal heuristic so the twin still produces a
sensible predicted picture. Deterministic only — no LLMs.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime
from typing import Any

from src.twin import features
from src.twin.road_state import CorridorState, WeatherState
from src.twin.scoring import bpr_congestion_ratio

logger = logging.getLogger(__name__)


class TrafficAgent:
    """Predicts per-corridor volume (veh/hour) and congestion ratio."""

    def __init__(
        self,
        model: Any | None = None,
        preprocessing: Any | None = None,
    ) -> None:
        """Create the agent.

        Args:
            model: Trained XGBoost regressor, or ``None`` to use the heuristic.
            preprocessing: Fitted transformer applied before the model, or ``None``.
        """
        self._model = model
        self._preprocessing = preprocessing

    @property
    def uses_model(self) -> bool:
        """True if a trained model backs predictions (vs. the heuristic)."""
        return self._model is not None

    def predict_volume(
        self,
        corridor: CorridorState,
        weather: WeatherState,
        when: datetime,
    ) -> float:
        """Predict traffic volume (veh/hour) for a corridor at a time.

        Args:
            corridor: Corridor geometry/capacity.
            weather: Current/forecast weather.
            when: Timestamp to predict for.

        Returns:
            Predicted volume in vehicles per hour (clamped to ``[0, capacity*1.3]``).
        """
        if self._model is None:
            volume = self._heuristic_volume(corridor, weather, when)
        else:
            try:
                frame = features.build_traffic_features(
                    when=when,
                    temperature_c=weather.temperature_c,
                    precipitation_mm=weather.precipitation_mm,
                    wind_speed_kmh=weather.wind_speed_kmh,
                    free_flow_speed_kmh=corridor.free_flow_speed_kmh,
                    length_km=corridor.length_km,
                    capacity_vph=corridor.capacity_vph,
                )
                matrix = (
                    self._preprocessing.transform(frame)
                    if self._preprocessing is not None
                    else frame.to_numpy()
                )
                volume = float(self._model.predict(matrix)[0])
            except Exception as exc:  # noqa: BLE001 — bad artifact -> heuristic.
                logger.error("Traffic model inference failed (%s); using heuristic", exc)
                volume = self._heuristic_volume(corridor, weather, when)

        return max(0.0, min(volume, corridor.capacity_vph * 1.3))

    def predicted_congestion_ratio(
        self, corridor: CorridorState, volume_vph: float
    ) -> float:
        """Convert predicted volume into a BPR congestion ratio (>= 1.0)."""
        return bpr_congestion_ratio(volume_vph, corridor.capacity_vph)

    @property
    def feature_importances(self) -> dict[str, float] | None:
        """Return ``{feature: importance}`` for the trained model, or ``None``.

        Surfaced on the Traffic Analytics page.
        """
        if self._model is None or not hasattr(self._model, "feature_importances_"):
            return None
        importances = list(self._model.feature_importances_)
        return dict(zip(features.TRAFFIC_FEATURES, (float(i) for i in importances)))

    @staticmethod
    def _heuristic_volume(
        corridor: CorridorState, weather: WeatherState, when: datetime
    ) -> float:
        """Deterministic diurnal volume estimate used when no model is loaded.

        Two Gaussian rush-hour peaks (~09:00, ~18:00), a weekend damping factor,
        and a small rain-induced increase. Scaled to corridor capacity.
        """
        hour = when.hour + when.minute / 60.0
        morning = math.exp(-((hour - 9.0) ** 2) / (2 * 1.6**2))
        evening = math.exp(-((hour - 18.0) ** 2) / (2 * 1.8**2))
        baseline = 0.18  # off-peak floor as a fraction of capacity
        peak = max(morning, evening)
        load = baseline + (0.82 - baseline) * peak

        if when.weekday() >= 5:  # weekends are lighter
            load *= 0.7
        if weather.precipitation_mm > 0.5:  # rain nudges more cars onto the road
            load *= 1.08

        return corridor.capacity_vph * min(1.15, load)
