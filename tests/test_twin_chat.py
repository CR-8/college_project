"""Tests for the provider-agnostic Ask-the-Twin chat agent.

The OpenAI-compatible client is faked, so these run with no network and no API key:
they verify provider resolution, the tool-call loop, and that tools execute the real
deterministic twin services.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from src.agents.live_traffic_agent import LiveTrafficAgent
from src.agents.mobility_agent import MobilityAgent
from src.agents.risk_agent import RiskAgent
from src.agents.traffic_agent import TrafficAgent
from src.agents.weather_agent import WeatherAgent
from src.agents.twin_chat import TwinChatAgent, resolve_provider
from src.config import LLMConfig, load_config
from src.twin.road_state import RoadState
from src.twin.twin_orchestrator import TwinOrchestrator


# --------------------------------------------------------------------------- #
# Fake OpenAI-compatible client
# --------------------------------------------------------------------------- #
def _msg(content: str | None = None, tool_calls: list[Any] | None = None) -> SimpleNamespace:
    return SimpleNamespace(content=content, tool_calls=tool_calls)


def _resp(message: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _tool_call(call_id: str, name: str, arguments: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=call_id, function=SimpleNamespace(name=name, arguments=arguments)
    )


class _FakeCompletions:
    def __init__(self, scripted: list[SimpleNamespace]) -> None:
        self._scripted = list(scripted)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        return self._scripted.pop(0)


class _FakeClient:
    def __init__(self, scripted: list[SimpleNamespace]) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(scripted))


@pytest.fixture
def orchestrator() -> TwinOrchestrator:
    """A heuristic-only orchestrator (simulate() makes no network calls)."""
    cfg = load_config()
    return TwinOrchestrator(
        cfg,
        WeatherAgent(cfg.endpoints.open_meteo_current),
        TrafficAgent(),
        RiskAgent(),
        MobilityAgent(cfg.mobility_weights),
        LiveTrafficAgent(
            mappls_route_eta_url="x",
            tomtom_flow_url="x",
            tomtom_incidents_url="x",
            mappls_key=None,
            tomtom_key=None,
        ),
    )


# --------------------------------------------------------------------------- #
# Provider resolution
# --------------------------------------------------------------------------- #
def test_resolve_groq(monkeypatch: pytest.MonkeyPatch) -> None:
    """Groq preset resolves base URL + provider-specific key."""
    monkeypatch.setattr(
        "src.agents.twin_chat.get_secret",
        lambda key, default=None: {"GROQ_API_KEY": "gk"}.get(key, default),
    )
    res = resolve_provider(LLMConfig(provider="groq", model="m"))
    assert res.base_url == "https://api.groq.com/openai/v1"
    assert res.api_key == "gk"
    assert res.key_source == "GROQ_API_KEY"


def test_resolve_custom_uses_generic_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Custom provider uses the configured base_url + generic LLM_API_KEY."""
    monkeypatch.setattr(
        "src.agents.twin_chat.get_secret",
        lambda key, default=None: {"LLM_API_KEY": "x"}.get(key, default),
    )
    res = resolve_provider(LLMConfig(provider="custom", base_url="http://local/v1"))
    assert res.base_url == "http://local/v1"
    assert res.api_key == "x"


def test_resolve_no_key_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """No matching secret -> api_key is None (panel stays disabled)."""
    monkeypatch.setattr("src.agents.twin_chat.get_secret", lambda key, default=None: default)
    res = resolve_provider(LLMConfig(provider="openrouter", model="m"))
    assert res.api_key is None


# --------------------------------------------------------------------------- #
# Tool-call loop
# --------------------------------------------------------------------------- #
def test_get_mobility_scores_tool(
    orchestrator: TwinOrchestrator, road_state: RoadState
) -> None:
    """A get_mobility_scores tool call runs the real MobilityAgent and is summarised."""
    client = _FakeClient(
        [
            _resp(_msg(tool_calls=[_tool_call("c1", "get_mobility_scores", "{}")])),
            _resp(_msg(content="Network UMI is 70.")),
        ]
    )
    agent = TwinChatAgent(
        client=client,
        model="test-model",
        orchestrator=orchestrator,
        mobility_agent=MobilityAgent(),
    )
    result = agent.ask("How's mobility right now?", road_state)

    assert result.text == "Network UMI is 70."
    assert len(result.tool_trace) == 1
    assert result.tool_trace[0]["name"] == "get_mobility_scores"
    assert result.tool_trace[0]["result"]["network_umi"] == 70.0
    # Two round-trips: one producing the tool call, one producing the answer.
    assert len(client.chat.completions.calls) == 2
    # The second request must include the tool-result message.
    second_msgs = client.chat.completions.calls[1]["messages"]
    assert any(m.get("role") == "tool" for m in second_msgs)


def test_simulate_scenario_tool(
    orchestrator: TwinOrchestrator, road_state: RoadState
) -> None:
    """A simulate_scenario tool call runs the orchestrator and never mutates base state."""
    args = '{"extra_rain_mm": 20, "at_hour": 18, "volume_multiplier": 1.3}'
    client = _FakeClient(
        [
            _resp(_msg(tool_calls=[_tool_call("c1", "simulate_scenario", args)])),
            _resp(_msg(content="Rain at 6pm lowers UMI.")),
        ]
    )
    baseline_umi = road_state.network_umi
    agent = TwinChatAgent(
        client=client,
        model="test-model",
        orchestrator=orchestrator,
        mobility_agent=MobilityAgent(),
    )
    result = agent.ask("What if it rains 20mm at 6pm?", road_state)

    assert result.text == "Rain at 6pm lowers UMI."
    trace = result.tool_trace[0]
    assert trace["name"] == "simulate_scenario"
    assert "network_umi" in trace["result"]
    assert trace["result"]["network_umi_baseline"] == baseline_umi
    # Base state untouched by the simulation tool.
    assert road_state.network_umi == baseline_umi


def test_no_tool_call_returns_direct_answer(
    orchestrator: TwinOrchestrator, road_state: RoadState
) -> None:
    """If the model answers without tools, the text is returned and trace is empty."""
    client = _FakeClient([_resp(_msg(content="Hello! Ask me about traffic."))])
    agent = TwinChatAgent(
        client=client,
        model="test-model",
        orchestrator=orchestrator,
        mobility_agent=MobilityAgent(),
    )
    result = agent.ask("hi", road_state)
    assert result.text == "Hello! Ask me about traffic."
    assert result.tool_trace == []
