"""Deterministic scoring formulas shared across agents.

Kept in one place so the predicted path (TrafficAgent), the live-fallback path
(LiveTrafficAgent) and the mobility scoring (MobilityAgent) all agree on the same
maths — and so the formulas are independently unit-testable.
"""

from __future__ import annotations

from dataclasses import dataclass


def bpr_congestion_ratio(
    volume_vph: float,
    capacity_vph: float,
    alpha: float = 0.15,
    beta: float = 4.0,
) -> float:
    """Bureau of Public Roads volume->delay congestion ratio.

    ``ratio = 1 + alpha * (volume / capacity) ** beta``

    Returns a multiplier on free-flow travel time: 1.0 means free flow, 2.0 means
    twice as long as free flow. This converts the model's predicted *volume* into a
    congestion *ratio* directly comparable with the live observed ratio.

    Args:
        volume_vph: Traffic volume in vehicles per hour.
        capacity_vph: Practical corridor capacity in vehicles per hour.
        alpha: BPR alpha coefficient (default 0.15).
        beta: BPR beta exponent (default 4.0).

    Returns:
        Congestion ratio >= 1.0.
    """
    if capacity_vph <= 0:
        return 1.0
    utilization = max(0.0, volume_vph) / capacity_vph
    return 1.0 + alpha * (utilization**beta)


def weather_penalty(precipitation_mm: float, wind_speed_kmh: float) -> float:
    """Map weather severity to a mobility penalty in ``[0, 1]``.

    Rain dominates (urban flooding/visibility); strong wind contributes a little.
    Saturates at 1.0 for heavy rain.

    Args:
        precipitation_mm: Precipitation in mm.
        wind_speed_kmh: Wind speed in km/h.

    Returns:
        Penalty in ``[0.0, 1.0]`` where 0.0 is benign weather.
    """
    rain_term = min(1.0, max(0.0, precipitation_mm) / 10.0)  # 10 mm -> full rain penalty
    wind_term = min(1.0, max(0.0, wind_speed_kmh) / 60.0)  # 60 km/h -> full wind penalty
    return min(1.0, 0.8 * rain_term + 0.2 * wind_term)


@dataclass(frozen=True)
class MobilityWeights:
    """Weights for the Urban Mobility Index components (should sum to 1.0)."""

    congestion: float = 0.5
    risk: float = 0.3
    weather: float = 0.2


def urban_mobility_index(
    congestion_ratio: float,
    risk_score: float,
    weather_pen: float,
    weights: MobilityWeights | None = None,
) -> float:
    """Compute the Urban Mobility Index (UMI), 0 (worst) .. 100 (best).

    Each component is normalised to ``[0, 1]`` where 1 is good, then combined with
    the configured weights and scaled to 0-100::

        congestion_component = clamp(1 / congestion_ratio, 0, 1)   # free flow -> 1
        risk_component       = 1 - clamp(risk_score, 0, 1)
        weather_component    = 1 - clamp(weather_pen, 0, 1)
        UMI = 100 * (w_c*cong + w_r*risk + w_w*weather)

    Args:
        congestion_ratio: Travel-time ratio (>= 1.0, 1.0 = free flow).
        risk_score: Accident-risk probability in ``[0, 1]``.
        weather_pen: Weather penalty in ``[0, 1]`` (see :func:`weather_penalty`).
        weights: Component weights; defaults to ``MobilityWeights()``.

    Returns:
        UMI in ``[0.0, 100.0]``.
    """
    w = weights or MobilityWeights()
    ratio = max(1.0, congestion_ratio)
    congestion_component = min(1.0, max(0.0, 1.0 / ratio))
    risk_component = 1.0 - min(1.0, max(0.0, risk_score))
    weather_component = 1.0 - min(1.0, max(0.0, weather_pen))
    score = (
        w.congestion * congestion_component
        + w.risk * risk_component
        + w.weather * weather_component
    )
    return round(100.0 * score, 2)


def risk_level_from_score(score: float) -> str:
    """Bucket a risk probability into a human-readable level."""
    if score >= 0.66:
        return "high"
    if score >= 0.33:
        return "moderate"
    return "low"
