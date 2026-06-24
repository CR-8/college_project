"""Feature schema shared by training (scripts/train_models.py) and inference.

Defining the column order in exactly one place guarantees the trained model and
the live agents see features in the same shape. ``scripts/train_models.py`` builds
DataFrames with these same column names from the Kaggle datasets.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

# Order matters: preprocessing + model were fit on these columns in this order.
TRAFFIC_FEATURES: list[str] = [
    "hour",
    "day_of_week",
    "is_weekend",
    "temperature_c",
    "precipitation_mm",
    "wind_speed_kmh",
    "free_flow_speed_kmh",
    "length_km",
    "capacity_vph",
]
TRAFFIC_TARGET = "volume_vph"

RISK_FEATURES: list[str] = [
    "hour",
    "day_of_week",
    "is_weekend",
    "temperature_c",
    "precipitation_mm",
    "wind_speed_kmh",
    "volume_vph",
    "congestion_ratio",
    "length_km",
]
RISK_TARGET = "is_high_risk"


def time_features(when: datetime) -> dict[str, float]:
    """Extract cyclical/time features used by both models.

    Args:
        when: Timestamp to extract features from.

    Returns:
        Dict with ``hour``, ``day_of_week`` and ``is_weekend``.
    """
    return {
        "hour": float(when.hour),
        "day_of_week": float(when.weekday()),
        "is_weekend": 1.0 if when.weekday() >= 5 else 0.0,
    }


def build_traffic_features(
    *,
    when: datetime,
    temperature_c: float,
    precipitation_mm: float,
    wind_speed_kmh: float,
    free_flow_speed_kmh: float,
    length_km: float,
    capacity_vph: float,
) -> pd.DataFrame:
    """Build a single-row traffic-model feature frame in ``TRAFFIC_FEATURES`` order."""
    row = time_features(when)
    row.update(
        temperature_c=temperature_c,
        precipitation_mm=precipitation_mm,
        wind_speed_kmh=wind_speed_kmh,
        free_flow_speed_kmh=free_flow_speed_kmh,
        length_km=length_km,
        capacity_vph=capacity_vph,
    )
    return pd.DataFrame([row], columns=TRAFFIC_FEATURES)


def build_risk_features(
    *,
    when: datetime,
    temperature_c: float,
    precipitation_mm: float,
    wind_speed_kmh: float,
    volume_vph: float,
    congestion_ratio: float,
    length_km: float,
) -> pd.DataFrame:
    """Build a single-row risk-model feature frame in ``RISK_FEATURES`` order."""
    row = time_features(when)
    row.update(
        temperature_c=temperature_c,
        precipitation_mm=precipitation_mm,
        wind_speed_kmh=wind_speed_kmh,
        volume_vph=volume_vph,
        congestion_ratio=congestion_ratio,
        length_km=length_km,
    )
    return pd.DataFrame([row], columns=RISK_FEATURES)
