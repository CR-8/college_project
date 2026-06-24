"""WeatherAgent — current weather via Open-Meteo (no API key required).

Plain deterministic service class. "Real-time" here means a TTL-cached poll of the
Open-Meteo REST API (see app-layer caching), not a streaming connection. Any network
failure degrades to a benign fallback so the dashboard never crashes.
"""

from __future__ import annotations

import logging

import requests

from src.twin.road_state import WeatherState

logger = logging.getLogger(__name__)

# WMO weather interpretation codes -> human-readable condition.
# https://open-meteo.com/en/docs (Weather variable documentation)
_WMO_CODES: dict[int, str] = {
    0: "clear",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "drizzle",
    55: "dense drizzle",
    61: "light rain",
    63: "rain",
    65: "heavy rain",
    66: "freezing rain",
    67: "heavy freezing rain",
    71: "light snow",
    73: "snow",
    75: "heavy snow",
    80: "rain showers",
    81: "rain showers",
    82: "violent rain showers",
    95: "thunderstorm",
    96: "thunderstorm with hail",
    99: "severe thunderstorm with hail",
}


def code_to_condition(code: int) -> str:
    """Map a WMO weather code to a human-readable condition label."""
    return _WMO_CODES.get(int(code), "unknown")


class WeatherAgent:
    """Fetches current weather for a lat/lon from Open-Meteo."""

    def __init__(self, endpoint: str, timeout_s: int = 10) -> None:
        """Create the agent.

        Args:
            endpoint: Open-Meteo current-forecast endpoint URL.
            timeout_s: Per-request timeout in seconds.
        """
        self._endpoint = endpoint
        self._timeout_s = timeout_s

    def fetch(self, lat: float, lon: float) -> WeatherState:
        """Return current weather at ``(lat, lon)``; falls back on failure.

        Args:
            lat: Latitude in decimal degrees.
            lon: Longitude in decimal degrees.

        Returns:
            A populated :class:`WeatherState` (observed) or a benign fallback.
        """
        params = {
            "latitude": lat,
            "longitude": lon,
            "current": ",".join(
                [
                    "temperature_2m",
                    "relative_humidity_2m",
                    "precipitation",
                    "wind_speed_10m",
                    "weather_code",
                ]
            ),
            "wind_speed_unit": "kmh",
            "timezone": "auto",
        }
        try:
            resp = requests.get(self._endpoint, params=params, timeout=self._timeout_s)
            resp.raise_for_status()
            current = resp.json()["current"]
            code = int(current.get("weather_code", 0))
            return WeatherState(
                temperature_c=float(current.get("temperature_2m", 25.0)),
                precipitation_mm=float(current.get("precipitation", 0.0)),
                wind_speed_kmh=float(current.get("wind_speed_10m", 0.0)),
                humidity_pct=float(current.get("relative_humidity_2m", 0.0)),
                weather_code=code,
                condition=code_to_condition(code),
                is_forecast=False,
            )
        except Exception as exc:  # noqa: BLE001 — never let weather crash the twin.
            logger.warning("Open-Meteo fetch failed (%s); using fallback weather", exc)
            return self._fallback()

    @staticmethod
    def _fallback() -> WeatherState:
        """Benign default weather used when the API is unreachable."""
        return WeatherState(
            temperature_c=27.0,
            precipitation_mm=0.0,
            wind_speed_kmh=8.0,
            humidity_pct=60.0,
            weather_code=1,
            condition="mainly clear (fallback)",
            is_forecast=False,
        )
