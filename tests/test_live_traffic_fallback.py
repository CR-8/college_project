"""Tests for LiveTrafficAgent's Mappls -> TomTom -> model fallback chain.

All three sources are mocked at the ``requests.get`` layer (routed by URL) so the real
parsing + chaining logic runs, and we assert the agent degrades correctly as each
source fails.
"""

from __future__ import annotations

from typing import Any, Callable

import pytest
import requests

from src.agents.live_traffic_agent import LiveTrafficAgent, LiveTrafficResult
from src.twin.road_state import CorridorState
from src.twin.scoring import bpr_congestion_ratio

MAPPLS_URL = "https://route.mappls.com/route/direction/route_eta/driving"
TOMTOM_FLOW_URL = "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json"
TOMTOM_INCIDENTS_URL = "https://api.tomtom.com/traffic/services/5/incidentDetails"


class _FakeResponse:
    """Minimal stand-in for ``requests.Response``."""

    def __init__(self, json_data: Any, status_code: int = 200) -> None:
        self._json = json_data
        self.status_code = status_code

    def json(self) -> Any:
        return self._json

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"status {self.status_code}")


def _router(
    *,
    mappls: Any = None,
    tomtom_flow: Any = None,
    incidents: Any = None,
    fail_mappls: bool = False,
    fail_tomtom: bool = False,
    fail_incidents: bool = False,
) -> Callable[..., _FakeResponse]:
    """Build a fake ``requests.get`` that responds based on the target URL."""

    def _get(url: str, params: Any = None, timeout: Any = None) -> _FakeResponse:
        if "route.mappls.com" in url:
            if fail_mappls:
                raise requests.ConnectionError("mappls down")
            return _FakeResponse(mappls)
        if "flowSegmentData" in url:
            if fail_tomtom:
                raise requests.ConnectionError("tomtom flow down")
            return _FakeResponse(tomtom_flow)
        if "incidentDetails" in url:
            if fail_incidents:
                raise requests.ConnectionError("tomtom incidents down")
            return _FakeResponse(incidents)
        raise AssertionError(f"unexpected url: {url}")

    return _get


@pytest.fixture
def agent() -> LiveTrafficAgent:
    """A LiveTrafficAgent with both keys present."""
    return LiveTrafficAgent(
        mappls_route_eta_url=MAPPLS_URL,
        tomtom_flow_url=TOMTOM_FLOW_URL,
        tomtom_incidents_url=TOMTOM_INCIDENTS_URL,
        mappls_key="fake-mappls",
        tomtom_key="fake-tomtom",
        timeout_s=5,
    )


def _patch_get(monkeypatch: pytest.MonkeyPatch, get_fn: Callable[..., Any]) -> None:
    monkeypatch.setattr("src.agents.live_traffic_agent.requests.get", get_fn)


# --------------------------------------------------------------------------- #
# Congestion fallback chain
# --------------------------------------------------------------------------- #
def test_uses_mappls_when_available(
    agent: LiveTrafficAgent, corridor: CorridorState, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mappls is the PRIMARY source and is used when it returns a valid route."""
    # 8 km at 38 km/h free-flow -> ~757.9 s; live 1200 s -> ratio ~1.583.
    _patch_get(
        monkeypatch,
        _router(mappls={"routes": [{"duration": 1200, "distance": 8000}]}),
    )
    result = agent.get_congestion(corridor, predicted_volume=5000.0)

    assert result.source == "mappls"
    assert result.congestion_ratio == pytest.approx(1200 / (8000 / (38 / 3.6)), rel=1e-3)
    assert result.live_duration_s == 1200


def test_falls_back_to_tomtom_when_mappls_fails(
    agent: LiveTrafficAgent, corridor: CorridorState, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When Mappls fails, the SECONDARY TomTom flow source is used."""
    _patch_get(
        monkeypatch,
        _router(
            fail_mappls=True,
            tomtom_flow={
                "flowSegmentData": {"currentTravelTime": 600, "freeFlowTravelTime": 300}
            },
        ),
    )
    result = agent.get_congestion(corridor, predicted_volume=5000.0)

    assert result.source == "tomtom_flow"
    assert result.congestion_ratio == pytest.approx(2.0)


def test_falls_back_to_model_when_both_fail(
    agent: LiveTrafficAgent, corridor: CorridorState, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When both live sources fail, the model-predicted volume drives the ratio."""
    _patch_get(monkeypatch, _router(fail_mappls=True, fail_tomtom=True))
    result = agent.get_congestion(corridor, predicted_volume=7200.0)

    assert result.source == "model_fallback"
    expected = bpr_congestion_ratio(7200.0, corridor.capacity_vph)
    assert result.congestion_ratio == pytest.approx(expected)


def test_no_keys_goes_straight_to_model_fallback(
    corridor: CorridorState, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no API keys, neither live source is attempted; model fallback is used."""
    keyless = LiveTrafficAgent(
        mappls_route_eta_url=MAPPLS_URL,
        tomtom_flow_url=TOMTOM_FLOW_URL,
        tomtom_incidents_url=TOMTOM_INCIDENTS_URL,
        mappls_key=None,
        tomtom_key=None,
    )

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("network must not be called when keys are absent")

    _patch_get(monkeypatch, _boom)
    result = keyless.get_congestion(corridor, predicted_volume=6000.0)
    assert result.source == "model_fallback"


def test_mappls_403_quota_falls_through(
    agent: LiveTrafficAgent, corridor: CorridorState, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Mappls 403 (quota/auth) degrades to TomTom rather than raising."""

    def _get(url: str, params: Any = None, timeout: Any = None) -> _FakeResponse:
        if "route.mappls.com" in url:
            return _FakeResponse({}, status_code=403)
        if "flowSegmentData" in url:
            return _FakeResponse(
                {"flowSegmentData": {"currentSpeed": 20, "freeFlowSpeed": 40}}
            )
        raise AssertionError(url)

    _patch_get(monkeypatch, _get)
    result = agent.get_congestion(corridor, predicted_volume=5000.0)
    assert result.source == "tomtom_flow"
    assert result.congestion_ratio == pytest.approx(2.0)


def test_chain_priority_order(
    agent: LiveTrafficAgent, corridor: CorridorState, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit priority check via stubbed source methods: mappls > tomtom > model."""
    monkeypatch.setattr(
        agent, "_fetch_mappls", lambda c: LiveTrafficResult(1.1, "mappls")
    )
    monkeypatch.setattr(
        agent, "_fetch_tomtom_flow", lambda c: LiveTrafficResult(2.2, "tomtom_flow")
    )
    assert agent.get_congestion(corridor, 5000.0).source == "mappls"

    monkeypatch.setattr(agent, "_fetch_mappls", lambda c: None)
    assert agent.get_congestion(corridor, 5000.0).source == "tomtom_flow"

    monkeypatch.setattr(agent, "_fetch_tomtom_flow", lambda c: None)
    assert agent.get_congestion(corridor, 5000.0).source == "model_fallback"


# --------------------------------------------------------------------------- #
# Incidents
# --------------------------------------------------------------------------- #
def test_get_incidents_parses_markers(
    agent: LiveTrafficAgent, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A TomTom incidents payload is parsed into IncidentMarker objects."""
    payload = {
        "incidents": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [77.66, 12.93]},
                "properties": {
                    "id": "abc",
                    "iconCategory": 6,
                    "magnitudeOfDelay": 2,
                    "events": [{"description": "Traffic jam", "code": 401}],
                },
            }
        ]
    }
    _patch_get(monkeypatch, _router(incidents=payload))
    markers = agent.get_incidents((77.45, 12.80, 77.78, 13.10))

    assert len(markers) == 1
    marker = markers[0]
    assert marker.category == "jam"
    assert marker.severity == 2
    assert marker.lat == pytest.approx(12.93)
    assert marker.lon == pytest.approx(77.66)
    assert marker.description == "Traffic jam"


def test_get_incidents_handles_failure(
    agent: LiveTrafficAgent, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing incidents feed yields an empty list, not an exception."""
    _patch_get(monkeypatch, _router(fail_incidents=True))
    assert agent.get_incidents((77.45, 12.80, 77.78, 13.10)) == []


def test_get_incidents_no_key_returns_empty(corridor: CorridorState) -> None:
    """Without a TomTom key, incidents are skipped (empty list)."""
    keyless = LiveTrafficAgent(
        mappls_route_eta_url=MAPPLS_URL,
        tomtom_flow_url=TOMTOM_FLOW_URL,
        tomtom_incidents_url=TOMTOM_INCIDENTS_URL,
        mappls_key=None,
        tomtom_key=None,
    )
    assert keyless.get_incidents((77.45, 12.80, 77.78, 13.10)) == []
