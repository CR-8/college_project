"""Shared pytest fixtures."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

# Make the project root importable (so ``import src...`` works under pytest).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.twin.road_state import (  # noqa: E402
    CorridorState,
    IncidentMarker,
    RoadState,
    WeatherState,
)


@pytest.fixture
def corridor() -> CorridorState:
    """A single representative corridor with start/end coordinates."""
    return CorridorState(
        id="orr_silkboard_marathahalli",
        name="ORR: Silk Board -> Marathahalli",
        center_lat=12.9370,
        center_lon=77.6620,
        start_lat=12.9172,
        start_lon=77.6238,
        end_lat=12.9568,
        end_lon=77.7011,
        length_km=8.0,
        free_flow_speed_kmh=38.0,
        capacity_vph=7200.0,
        predicted_volume=5000.0,
        predicted_congestion_ratio=1.3,
        observed_congestion_ratio=1.6,
        risk_score=0.3,
        risk_level="moderate",
        umi=70.0,
        incidents=[
            IncidentMarker(id="i1", lat=12.93, lon=77.66, category="jam", severity=2)
        ],
    )


@pytest.fixture
def road_state(corridor: CorridorState) -> RoadState:
    """A minimal but complete RoadState for immutability tests."""
    return RoadState(
        timestamp=datetime(2026, 6, 21, 9, 0, tzinfo=timezone.utc),
        city="Bengaluru",
        weather=WeatherState(
            temperature_c=27.0,
            precipitation_mm=0.0,
            wind_speed_kmh=8.0,
            humidity_pct=60.0,
            weather_code=1,
            condition="mainly clear",
        ),
        corridors=[corridor],
        network_umi=70.0,
    )
