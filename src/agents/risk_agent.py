"""RiskAgent — predicts per-corridor accident risk.

Wraps the trained RandomForest classifier (``predict_proba``). Falls back to a
deterministic heuristic combining rain, night-time, and congestion when the model
artifact isn't available. Deterministic only — no LLMs.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from src.twin import features
from src.twin.road_state import CorridorState, WeatherState
from src.twin.scoring import risk_level_from_score

logger = logging.getLogger(__name__)


class RiskAgent:
    """Predicts accident-risk probability (0..1) and a bucketed level."""

    def __init__(
        self,
        model: Any | None = None,
        preprocessing: Any | None = None,
    ) -> None:
        """Create the agent.

        Args:
            model: Trained RandomForest classifier, or ``None`` for the heuristic.
            preprocessing: Fitted transformer applied before the model, or ``None``.
        """
        self._model = model
        self._preprocessing = preprocessing

    @property
    def uses_model(self) -> bool:
        """True if a trained model backs predictions (vs. the heuristic)."""
        return self._model is not None

    def predict_risk(
        self,
        corridor: CorridorState,
        weather: WeatherState,
        volume_vph: float,
        congestion_ratio: float,
        when: datetime,
    ) -> tuple[float, str]:
        """Predict accident-risk probability and level for a corridor.

        Args:
            corridor: Corridor geometry.
            weather: Current/forecast weather.
            volume_vph: Predicted traffic volume.
            congestion_ratio: Effective congestion ratio.
            when: Timestamp to predict for.

        Returns:
            ``(risk_score, risk_level)`` with ``risk_score`` in ``[0, 1]``.
        """
        if self._model is None:
            score = self._heuristic_risk(weather, congestion_ratio, when)
        else:
            try:
                frame = features.build_risk_features(
                    when=when,
                    temperature_c=weather.temperature_c,
                    precipitation_mm=weather.precipitation_mm,
                    wind_speed_kmh=weather.wind_speed_kmh,
                    volume_vph=volume_vph,
                    congestion_ratio=congestion_ratio,
                    length_km=corridor.length_km,
                )
                matrix = (
                    self._preprocessing.transform(frame)
                    if self._preprocessing is not None
                    else frame.to_numpy()
                )
                # Probability of the positive (high-risk) class.
                score = float(self._model.predict_proba(matrix)[0][1])
            except Exception as exc:  # noqa: BLE001 — bad artifact -> heuristic.
                logger.error("Risk model inference failed (%s); using heuristic", exc)
                score = self._heuristic_risk(weather, congestion_ratio, when)

        score = max(0.0, min(1.0, score))
        return score, risk_level_from_score(score)

    @property
    def feature_importances(self) -> dict[str, float] | None:
        """Return ``{feature: importance}`` for the trained model, or ``None``.

        Surfaced on the Risk Analytics page.
        """
        if self._model is None or not hasattr(self._model, "feature_importances_"):
            return None
        importances = list(self._model.feature_importances_)
        return dict(zip(features.RISK_FEATURES, (float(i) for i in importances)))

    @staticmethod
    def _heuristic_risk(
        weather: WeatherState, congestion_ratio: float, when: datetime
    ) -> float:
        """Deterministic risk estimate used when no model is loaded.

        Combines rain, low-light hours, and congestion into a probability.
        """
        rain_term = min(1.0, weather.precipitation_mm / 8.0)
        night_term = 1.0 if (when.hour >= 21 or when.hour <= 5) else 0.0
        congestion_term = min(1.0, max(0.0, congestion_ratio - 1.0) / 1.5)
        score = 0.12 + 0.45 * rain_term + 0.18 * night_term + 0.25 * congestion_term
        return min(1.0, score)
