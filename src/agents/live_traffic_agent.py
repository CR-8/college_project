"""LiveTrafficAgent — live congestion with a 3-step fallback chain + incidents.

Congestion source priority (per spec):
    1. Mappls ``route_eta`` (PRIMARY) — live travel time vs. free-flow time.
    2. TomTom flow segment data (SECONDARY) — current vs. free-flow speed.
    3. Model fallback — derive a ratio from the XGBoost-predicted volume already in
       ``RoadState`` (never leave the field empty).

Incident markers come from the TomTom incidents API (Mappls routing has no incidents
feed). Every external call is wrapped; a failure returns ``None``/``[]`` so the chain
degrades cleanly. The source actually used is logged.

"Real-time" = TTL-cached polling (caching is applied at the app layer), not streaming.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import requests

from src.twin.road_state import CorridorState, IncidentMarker
from src.twin.scoring import bpr_congestion_ratio

logger = logging.getLogger(__name__)

# Mask API keys/tokens that ``requests`` embeds in the URL query string of its
# HTTPError messages — otherwise a failed call would leak the secret into the logs.
_SECRET_PARAM_RE = re.compile(r"(access_token|key|token)=[^&\s]+", re.IGNORECASE)


def _redact(value: object) -> str:
    """Return ``str(value)`` with any access_token/key/token query values masked."""
    return _SECRET_PARAM_RE.sub(r"\1=***", str(value))

# TomTom incident iconCategory -> label.
# https://developer.tomtom.com/traffic-api/documentation/traffic-incidents/incident-details
_TOMTOM_ICON_CATEGORY: dict[int, str] = {
    0: "unknown",
    1: "accident",
    2: "fog",
    3: "dangerous conditions",
    4: "rain",
    5: "ice",
    6: "jam",
    7: "lane closed",
    8: "road closed",
    9: "road works",
    10: "wind",
    11: "flooding",
    14: "broken down vehicle",
}

# Field projection for the TomTom incidentDetails v5 endpoint.
_TOMTOM_INCIDENT_FIELDS = (
    "{incidents{type,geometry{type,coordinates},"
    "properties{iconCategory,magnitudeOfDelay,events{description,code}}}}"
)


@dataclass(frozen=True)
class LiveTrafficResult:
    """Outcome of a live-congestion lookup for one corridor."""

    congestion_ratio: float
    source: str  # "mappls" | "tomtom_flow" | "model_fallback"
    live_duration_s: float | None = None
    free_flow_duration_s: float | None = None


class LiveTrafficAgent:
    """Fetches live congestion (with fallback chain) and live incidents."""

    def __init__(
        self,
        *,
        mappls_route_eta_url: str,
        tomtom_flow_url: str,
        tomtom_incidents_url: str,
        mappls_key: str | None,
        tomtom_key: str | None,
        timeout_s: int = 10,
        region: str = "ind",
    ) -> None:
        """Create the agent.

        Args:
            mappls_route_eta_url: Base URL for Mappls route_eta driving.
            tomtom_flow_url: TomTom flow segment data URL.
            tomtom_incidents_url: TomTom incident details URL.
            mappls_key: Mappls REST access token, or ``None`` to skip Mappls.
            tomtom_key: TomTom API key, or ``None`` to skip TomTom.
            timeout_s: Per-request timeout in seconds.
            region: Mappls region code (``"ind"`` for India).
        """
        self._mappls_url = mappls_route_eta_url
        self._tomtom_flow_url = tomtom_flow_url
        self._tomtom_incidents_url = tomtom_incidents_url
        self._mappls_key = mappls_key
        self._tomtom_key = tomtom_key
        self._timeout_s = timeout_s
        self._region = region
        # Once a source returns 401/403, the key is bad for the whole session — stop
        # calling it (otherwise every corridor on every poll re-hits a dead endpoint).
        self._mappls_auth_failed = False
        self._tomtom_auth_failed = False

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def get_congestion(
        self, corridor: CorridorState, predicted_volume: float
    ) -> LiveTrafficResult:
        """Return live congestion for a corridor, degrading through the chain.

        Args:
            corridor: Corridor to look up (uses start/end for Mappls, center for TomTom).
            predicted_volume: XGBoost-predicted volume, used by the final fallback.

        Returns:
            A :class:`LiveTrafficResult`; never raises, never empty.
        """
        result = self._fetch_mappls(corridor) or self._fetch_tomtom_flow(corridor)
        if result is None:
            result = self._model_fallback(corridor, predicted_volume)
        logger.info(
            "Corridor %s congestion=%.3f via %s",
            corridor.id,
            result.congestion_ratio,
            result.source,
        )
        return result

    def get_incidents(
        self, bbox: tuple[float, float, float, float]
    ) -> list[IncidentMarker]:
        """Fetch live incident markers within a bbox from TomTom.

        Args:
            bbox: ``(min_lon, min_lat, max_lon, max_lat)``.

        Returns:
            A list of :class:`IncidentMarker` (empty on failure or no key).
        """
        if not self._tomtom_key or self._tomtom_auth_failed:
            logger.info("No usable TomTom key; skipping incidents feed")
            return []
        min_lon, min_lat, max_lon, max_lat = bbox
        params = {
            "bbox": f"{min_lon},{min_lat},{max_lon},{max_lat}",
            "fields": _TOMTOM_INCIDENT_FIELDS,
            "language": "en-GB",
            "key": self._tomtom_key,
        }
        try:
            resp = requests.get(
                self._tomtom_incidents_url, params=params, timeout=self._timeout_s
            )
            if resp.status_code in (401, 403):
                self._tomtom_auth_failed = True
                logger.warning(
                    "TomTom auth failed (HTTP %d); disabling TomTom for this session",
                    resp.status_code,
                )
                return []
            resp.raise_for_status()
            return self._parse_incidents(resp.json())
        except Exception as exc:  # noqa: BLE001 — incidents are non-critical.
            logger.warning("TomTom incidents fetch failed (%s)", _redact(exc))
            return []

    # ------------------------------------------------------------------ #
    # Source 1: Mappls route_eta (PRIMARY)
    # ------------------------------------------------------------------ #
    def _fetch_mappls(self, corridor: CorridorState) -> LiveTrafficResult | None:
        """Try Mappls route_eta; return ``None`` on missing key/coords/failure."""
        if not self._mappls_key or self._mappls_auth_failed:
            return None
        if None in (
            corridor.start_lat,
            corridor.start_lon,
            corridor.end_lat,
            corridor.end_lon,
        ):
            logger.info("Corridor %s missing start/end; skipping Mappls", corridor.id)
            return None

        # route_eta path format: {lon1},{lat1};{lon2},{lat2}
        coords = (
            f"{corridor.start_lon},{corridor.start_lat};"
            f"{corridor.end_lon},{corridor.end_lat}"
        )
        url = f"{self._mappls_url}/{coords}"
        params = {
            "region": self._region,
            "access_token": self._mappls_key,
            # rtype must stay default (0/optimal) for route_eta — rtype=1 unsupported.
        }
        try:
            resp = requests.get(url, params=params, timeout=self._timeout_s)
            if resp.status_code in (401, 403):
                self._mappls_auth_failed = True
                logger.warning(
                    "Mappls auth failed (HTTP %d) for %s; disabling Mappls for this session",
                    resp.status_code,
                    corridor.id,
                )
                return None
            resp.raise_for_status()
            payload = resp.json()
            routes = payload.get("routes") or []
            if not routes:
                return None
            route = routes[0]
            live_duration_s = float(route["duration"])  # seconds, live traffic applied
            distance_m = float(route["distance"])  # meters
            free_flow_duration_s = self._free_flow_seconds(
                distance_m, corridor.free_flow_speed_kmh
            )
            if free_flow_duration_s <= 0:
                return None
            ratio = max(1.0, live_duration_s / free_flow_duration_s)
            return LiveTrafficResult(
                congestion_ratio=ratio,
                source="mappls",
                live_duration_s=live_duration_s,
                free_flow_duration_s=free_flow_duration_s,
            )
        except Exception as exc:  # noqa: BLE001 — fall through to TomTom.
            logger.warning("Mappls route_eta failed for %s (%s)", corridor.id, _redact(exc))
            return None

    # ------------------------------------------------------------------ #
    # Source 2: TomTom flow (SECONDARY / fallback)
    # ------------------------------------------------------------------ #
    def _fetch_tomtom_flow(self, corridor: CorridorState) -> LiveTrafficResult | None:
        """Try TomTom flow segment data at the corridor center; ``None`` on failure."""
        if not self._tomtom_key or self._tomtom_auth_failed:
            return None
        params = {
            "point": f"{corridor.center_lat},{corridor.center_lon}",
            "key": self._tomtom_key,
        }
        try:
            resp = requests.get(
                self._tomtom_flow_url, params=params, timeout=self._timeout_s
            )
            if resp.status_code in (401, 403):
                self._tomtom_auth_failed = True
                logger.warning(
                    "TomTom auth failed (HTTP %d); disabling TomTom for this session",
                    resp.status_code,
                )
                return None
            resp.raise_for_status()
            data = resp.json().get("flowSegmentData", {})
            current_tt = data.get("currentTravelTime")
            free_tt = data.get("freeFlowTravelTime")
            if current_tt and free_tt and free_tt > 0:
                ratio = max(1.0, float(current_tt) / float(free_tt))
                return LiveTrafficResult(
                    congestion_ratio=ratio,
                    source="tomtom_flow",
                    live_duration_s=float(current_tt),
                    free_flow_duration_s=float(free_tt),
                )
            # Fall back to speed ratio if travel times are absent.
            current_speed = float(data.get("currentSpeed", 0.0))
            free_speed = float(data.get("freeFlowSpeed", 0.0))
            if current_speed > 0 and free_speed > 0:
                ratio = max(1.0, free_speed / current_speed)
                return LiveTrafficResult(congestion_ratio=ratio, source="tomtom_flow")
            return None
        except Exception as exc:  # noqa: BLE001 — fall through to model fallback.
            logger.warning("TomTom flow failed for %s (%s)", corridor.id, _redact(exc))
            return None

    # ------------------------------------------------------------------ #
    # Source 3: model fallback (LAST RESORT)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _model_fallback(
        corridor: CorridorState, predicted_volume: float
    ) -> LiveTrafficResult:
        """Derive congestion from the model-predicted volume (BPR). Never fails."""
        ratio = bpr_congestion_ratio(predicted_volume, corridor.capacity_vph)
        return LiveTrafficResult(congestion_ratio=ratio, source="model_fallback")

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _free_flow_seconds(distance_m: float, free_flow_speed_kmh: float) -> float:
        """Free-flow travel time (s) for a distance at a free-flow speed."""
        if free_flow_speed_kmh <= 0:
            return 0.0
        return distance_m / (free_flow_speed_kmh / 3.6)  # km/h -> m/s

    @classmethod
    def _parse_incidents(cls, payload: dict) -> list[IncidentMarker]:
        """Parse a TomTom v5 incidentDetails payload into markers (defensively)."""
        markers: list[IncidentMarker] = []
        for idx, feature in enumerate(payload.get("incidents", [])):
            try:
                geometry = feature.get("geometry", {})
                coords = geometry.get("coordinates") or []
                lon, lat = cls._first_point(geometry.get("type", ""), coords)
                if lon is None or lat is None:
                    continue
                props = feature.get("properties", {})
                category = _TOMTOM_ICON_CATEGORY.get(
                    int(props.get("iconCategory", 0)), "unknown"
                )
                events = props.get("events") or []
                description = events[0].get("description", "") if events else ""
                markers.append(
                    IncidentMarker(
                        id=str(props.get("id", idx)),
                        lat=float(lat),
                        lon=float(lon),
                        category=category,
                        description=description,
                        severity=int(props.get("magnitudeOfDelay", 0) or 0),
                    )
                )
            except Exception as exc:  # noqa: BLE001 — skip a malformed incident.
                logger.debug("Skipping malformed incident: %s", exc)
        return markers

    @staticmethod
    def _first_point(
        geom_type: str, coords: list
    ) -> tuple[float | None, float | None]:
        """Return the first ``(lon, lat)`` of a Point/LineString geometry."""
        if not coords:
            return None, None
        if geom_type == "Point":
            return coords[0], coords[1]
        # LineString / MultiLineString: drill down to the first coordinate pair.
        node = coords
        while isinstance(node, list) and node and isinstance(node[0], list):
            node = node[0]
        if isinstance(node, list) and len(node) >= 2:
            return node[0], node[1]
        return None, None
