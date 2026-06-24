"""TwinChatAgent — the optional "Ask the Twin" panel (provider-agnostic).

Lets a user ask a natural-language question; the LLM calls the twin's tools
(``simulate_scenario`` -> ``TwinOrchestrator.simulate``, ``get_mobility_scores`` ->
``MobilityAgent.compute_scores``) and explains the result in words.

DECOUPLED FROM ANY SINGLE VENDOR: this uses the OpenAI-compatible Chat Completions
API (native function/tool calling — NOT LangChain or any agent framework), so it works
unchanged against OpenRouter, Groq, OpenAI, Together, or a self-hosted endpoint. Only
the ``base_url`` + API key + model name differ between providers.

The LLM never touches the deterministic twin logic directly — it can only call the two
whitelisted tools, which run the same plain-Python services as the rest of the app.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from src.agents.mobility_agent import MobilityAgent
from src.config import LLMConfig, get_secret
from src.twin.road_state import RoadState
from src.twin.twin_orchestrator import Scenario, TwinOrchestrator

logger = logging.getLogger(__name__)

# OpenAI-compatible providers: base URL + the env var their key lives under.
# A generic LLM_API_KEY is always accepted as an override/fallback.
LLM_PRESETS: dict[str, dict[str, str]] = {
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY"},
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY"},
    "openai": {"base_url": "https://api.openai.com/v1", "key_env": "OPENAI_API_KEY"},
    "together": {"base_url": "https://api.together.xyz/v1", "key_env": "TOGETHER_API_KEY"},
}


@dataclass
class ProviderResolution:
    """Resolved connection details for an OpenAI-compatible provider."""

    base_url: str | None
    api_key: str | None
    key_source: str  # which env/secret name supplied the key (for diagnostics)


def resolve_provider(llm: LLMConfig) -> ProviderResolution:
    """Resolve base URL + API key for the configured provider from secrets.

    Resolution: provider-specific key (e.g. ``GROQ_API_KEY``) first, then the generic
    ``LLM_API_KEY``. Base URL comes from the preset, or ``llm.base_url`` for ``custom``.

    Args:
        llm: The parsed LLM configuration.

    Returns:
        A :class:`ProviderResolution` (``api_key`` may be ``None`` if unset).
    """
    preset = LLM_PRESETS.get(llm.provider)
    if preset is not None:
        key = get_secret(preset["key_env"]) or get_secret("LLM_API_KEY")
        source = preset["key_env"] if get_secret(preset["key_env"]) else "LLM_API_KEY"
        return ProviderResolution(preset["base_url"], key, source)

    # custom / unknown provider: rely on explicit base_url + generic key.
    return ProviderResolution(llm.base_url, get_secret("LLM_API_KEY"), "LLM_API_KEY")


def build_chat_client(base_url: str | None, api_key: str) -> Any:
    """Construct an OpenAI-compatible client (lazy import of the ``openai`` SDK).

    Args:
        base_url: Provider base URL (``None`` uses the SDK default = OpenAI).
        api_key: API key for the provider.

    Returns:
        An ``openai.OpenAI`` instance.

    Raises:
        ImportError: If the optional ``openai`` package isn't installed.
    """
    try:
        from openai import OpenAI  # noqa: PLC0415 — optional dependency.
    except ImportError as exc:  # pragma: no cover - import guard
        raise ImportError(
            "The 'openai' package is required for the chat panel. "
            "Install it with: pip install openai"
        ) from exc
    return OpenAI(base_url=base_url, api_key=api_key)


@dataclass
class ChatResult:
    """Outcome of one :meth:`TwinChatAgent.ask` call."""

    text: str
    tool_trace: list[dict[str, Any]] = field(default_factory=list)


class TwinChatAgent:
    """Routes NL questions to the twin's tools via an OpenAI-compatible LLM."""

    def __init__(
        self,
        *,
        client: Any,
        model: str,
        orchestrator: TwinOrchestrator,
        mobility_agent: MobilityAgent,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        max_tool_steps: int = 4,
    ) -> None:
        """Create the chat agent.

        Args:
            client: An OpenAI-compatible client (see :func:`build_chat_client`).
            model: Provider-specific model id.
            orchestrator: Twin orchestrator (exposes ``simulate``).
            mobility_agent: Mobility agent (exposes ``compute_scores``).
            temperature: Sampling temperature.
            max_tokens: Max completion tokens per turn.
            max_tool_steps: Safety cap on tool-call round-trips.
        """
        self._client = client
        self._model = model
        self._orch = orchestrator
        self._mobility = mobility_agent
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._max_tool_steps = max_tool_steps

    # ------------------------------------------------------------------ #
    # Tool schemas (OpenAI function-calling format)
    # ------------------------------------------------------------------ #
    @staticmethod
    def tools_spec() -> list[dict[str, Any]]:
        """Return the OpenAI-format tool/function schemas exposed to the model."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "simulate_scenario",
                    "description": (
                        "Run a what-if traffic scenario on the digital twin and return "
                        "the resulting network + per-corridor mobility. Use this for "
                        "questions like 'what if it rains', 'what about the evening "
                        "rush', or 'what if we close corridor X'."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "extra_rain_mm": {"type": "number", "description": "Rain to add to current weather, mm."},
                            "temperature_delta_c": {"type": "number", "description": "Temperature offset, deg C."},
                            "volume_multiplier": {"type": "number", "description": "Scale on predicted traffic volume (1.0 = no change)."},
                            "at_hour": {"type": "integer", "minimum": 0, "maximum": 23, "description": "Hour of day to evaluate (0-23)."},
                            "closed_corridor_ids": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Corridor ids to treat as closed.",
                            },
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_mobility_scores",
                    "description": (
                        "Return the current (live) network Urban Mobility Index and a "
                        "per-corridor breakdown of congestion, risk and UMI. Use this to "
                        "answer questions about the situation right now."
                    ),
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        ]

    # ------------------------------------------------------------------ #
    # Tool execution (the only twin access the LLM has)
    # ------------------------------------------------------------------ #
    def _execute_tool(
        self, name: str, arguments: dict[str, Any], base_state: RoadState
    ) -> dict[str, Any]:
        """Execute a whitelisted tool and return a JSON-serialisable result."""
        if name == "get_mobility_scores":
            return self._mobility.compute_scores(base_state)

        if name == "simulate_scenario":
            scenario = Scenario(
                label=arguments.get("label", "ask-the-twin"),
                extra_rain_mm=float(arguments.get("extra_rain_mm", 0.0) or 0.0),
                temperature_delta_c=float(arguments.get("temperature_delta_c", 0.0) or 0.0),
                volume_multiplier=float(arguments.get("volume_multiplier", 1.0) or 1.0),
                at_hour=arguments.get("at_hour"),
                closed_corridor_ids=list(arguments.get("closed_corridor_ids", []) or []),
            )
            future = self._orch.simulate(base_state, scenario)
            summary = self._mobility.compute_scores(future)
            summary["scenario"] = scenario.model_dump()
            summary["network_umi_baseline"] = base_state.network_umi
            return summary

        return {"error": f"unknown tool {name!r}"}

    # ------------------------------------------------------------------ #
    # Conversation
    # ------------------------------------------------------------------ #
    def _system_prompt(self, base_state: RoadState) -> str:
        """Build the grounding system prompt describing the current twin state."""
        corridors = ", ".join(f"{c.name} (id={c.id})" for c in base_state.corridors)
        return (
            "You are 'Ask the Twin', the assistant for the CityTwin digital twin of "
            f"{base_state.city}. The current network UMI (0-100, higher is better) is "
            f"{base_state.network_umi:.0f}. Corridors: {corridors}. "
            "Answer questions about live mobility and run what-if scenarios by calling "
            "the provided tools — do not invent numbers. After calling a tool, explain "
            "the result in plain language, citing the UMI and the corridors that change "
            "most. Keep answers concise."
        )

    def ask(
        self,
        question: str,
        base_state: RoadState,
        history: list[dict[str, str]] | None = None,
    ) -> ChatResult:
        """Answer a question, letting the model call the twin's tools as needed.

        Args:
            question: The user's natural-language question.
            base_state: Current twin state the tools operate on.
            history: Prior ``{"role", "content"}`` user/assistant turns for context.

        Returns:
            A :class:`ChatResult` with the final answer and a trace of tool calls.
        """
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._system_prompt(base_state)}
        ]
        messages.extend(history or [])
        messages.append({"role": "user", "content": question})

        tools = self.tools_spec()
        trace: list[dict[str, Any]] = []

        for _ in range(self._max_tool_steps):
            response = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=self._temperature,
                max_tokens=self._max_tokens,
            )
            message = response.choices[0].message
            tool_calls = getattr(message, "tool_calls", None)

            if not tool_calls:
                return ChatResult(text=message.content or "", tool_trace=trace)

            # Record the assistant turn (with its tool calls) before answering them.
            messages.append(
                {
                    "role": "assistant",
                    "content": message.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )

            for tc in tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = self._execute_tool(tc.function.name, args, base_state)
                trace.append({"name": tc.function.name, "arguments": args, "result": result})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result, default=str),
                    }
                )

        # Tool-step budget exhausted: ask once more for a plain summary.
        logger.warning("Max tool steps reached; requesting final summary")
        final = self._client.chat.completions.create(
            model=self._model,
            messages=messages + [
                {"role": "user", "content": "Summarise the findings so far in plain language."}
            ],
            temperature=self._temperature,
            max_tokens=self._max_tokens,
        )
        return ChatResult(text=final.choices[0].message.content or "", tool_trace=trace)
