"""Simulator tab — what-if scenarios on a cloned twin state.

The live twin is never mutated: every run clones the current state, applies a
:class:`Scenario`, and recomputes the model pipeline. Results show the selected
corridor's Current vs Future headline metrics plus a decomposition of which input
drove the UMI change. The future state is stored in
``st.session_state['sim_states'][corridor_id]`` so the Live Twin tab can show a
Current vs Simulated comparison.

Capacity reduction is modelled BPR-equivalently as a proportional volume increase
(the orchestrator derives congestion from ``volume / capacity``), since the real
``Scenario`` exposes a volume multiplier rather than a capacity field.
"""

from __future__ import annotations

import html

import plotly.graph_objects as go
import streamlit as st

from src.dashboard import components as ui
from src.dashboard import data_loaders as dl
from src.twin.road_state import CorridorState, RoadState
from src.twin.twin_orchestrator import Scenario

# preset → (rainfall_delta 0–1, traffic_increase_%, capacity_reduction_%)
PRESETS: dict[str, tuple[float, int, int] | None] = {
    "Custom": None,
    "Heavy Rain": (0.8, 10, 0),
    "Rush Hour Surge": (0.0, 40, 0),
    "Road Closure": (0.0, 20, 50),
}


def _volume_multiplier(traffic_pct: float, capacity_pct: float) -> float:
    """Combined volume multiplier: traffic surge × inverse capacity factor."""
    return (1.0 + traffic_pct / 100.0) / max(0.2, 1.0 - capacity_pct / 100.0)


def _scenario(rainfall: float, traffic: int, capacity: int, label: str) -> Scenario:
    """Build a :class:`Scenario` from the slider inputs."""
    return Scenario(
        label=label if label != "Custom" else "custom",
        extra_rain_mm=rainfall * 10.0,
        volume_multiplier=_volume_multiplier(traffic, capacity),
    )


def _compute_drivers(
    state: RoadState, cid: str, rainfall: float, traffic: int, capacity: int
) -> list[tuple[str, float]]:
    """Marginal UMI impact of each non-zero input vs a null-scenario baseline."""
    base_umi = dl.run_simulation(state, Scenario()).get_corridor(cid).umi
    drivers: list[tuple[str, float]] = []
    if rainfall > 0:
        umi = dl.run_simulation(state, Scenario(extra_rain_mm=rainfall * 10.0)).get_corridor(cid).umi
        drivers.append((f"Rainfall +{rainfall:.2f}", umi - base_umi))
    if traffic > 0:
        umi = dl.run_simulation(
            state, Scenario(volume_multiplier=1.0 + traffic / 100.0)
        ).get_corridor(cid).umi
        drivers.append((f"Traffic +{traffic}%", umi - base_umi))
    if capacity > 0:
        umi = dl.run_simulation(
            state, Scenario(volume_multiplier=_volume_multiplier(0, capacity))
        ).get_corridor(cid).umi
        drivers.append((f"Capacity −{capacity}%", umi - base_umi))
    return drivers


def _delta_html(cur: float, fut: float, *, good_up: bool, fmt: str = "{:.2f}") -> str:
    """Coloured ▲/▼ delta annotation (green = better, red = worse)."""
    d = fut - cur
    if abs(d) < 1e-9:
        return f'<span style="color:{ui.COLORS["muted"]}"> → 0</span>'
    up = d > 0
    good = up == good_up
    color = ui.COLORS["success"] if good else ui.COLORS["danger"]
    arrow = "▲" if up else "▼"
    return f'<span style="color:{color}"> {arrow} {fmt.format(abs(d))}</span>'


def _state_card(corridor: CorridorState, label: str, *, border: str | None = None,
                ref: CorridorState | None = None) -> str:
    """Render a Current/Future headline card; ``ref`` (the current state) adds deltas."""
    style = f"border:1px solid {border};" if border else ""

    def row(key: str, value: str, delta: str = "") -> str:
        return (f'<div class="ct-row"><span class="k">{key}</span>'
                f'<span class="v">{value}{delta}</span></div>')

    idx = ui.congestion_index(corridor)
    umi_d = cong_d = vol_d = ""
    risk_extra = ""
    if ref is not None:
        umi_d = _delta_html(ref.umi, corridor.umi, good_up=True, fmt="{:.0f}")
        cong_d = _delta_html(ui.congestion_index(ref), idx, good_up=False, fmt="{:.2f}")
        vol_d = _delta_html(ref.predicted_volume, corridor.predicted_volume,
                            good_up=False, fmt="{:,.0f}")
        if ref.risk_level != corridor.risk_level:
            risk_extra = f' <span class="k">(was {ref.risk_level.upper()})</span>'

    return (
        f'<div class="ct-card" style="{style}">'
        f'<div class="ct-kpi-label">{html.escape(label)}</div>'
        f'{row("UMI", f"<span style=\'color:{ui.umi_color(corridor.umi)}\'>{corridor.umi:.0f}</span>", umi_d)}'
        f'{row("Congestion Index", f"{idx:.2f}", cong_d)}'
        f'{row("Risk Level", f"<span style=\'color:{ui.risk_color(corridor.risk_level)}\'>{corridor.risk_level.upper()}</span>{risk_extra}")}'
        f'{row("Traffic Volume", f"{corridor.predicted_volume:,.0f} veh/h", vol_d)}'
        f'</div>'
    )


def _render_driver_chart(drivers: list[tuple[str, float]]) -> None:
    """Horizontal bar of each input's UMI impact (negative red, positive green)."""
    if not drivers:
        st.caption("No non-zero inputs — adjust a slider and run again.")
        return
    labels = [n for n, _ in drivers]
    values = [round(d, 2) for _, d in drivers]
    colors = [ui.COLORS["danger"] if d < 0 else ui.COLORS["success"] for d in values]
    fig = go.Figure(
        go.Bar(x=values, y=labels, orientation="h", marker_color=colors,
               text=[f"{v:+.1f}" for v in values], textposition="outside",
               hovertemplate="%{y}: %{x:+.2f} UMI<extra></extra>")
    )
    ui.apply_plotly_theme(fig)
    fig.update_xaxes(showgrid=False, zeroline=True, zerolinecolor=ui.COLORS["border"], title="UMI impact")
    fig.update_yaxes(showgrid=False)
    fig.update_layout(
        title=dict(text="What drove the change", x=0.02, xanchor="left",
                   font=dict(size=14, color=ui.COLORS["text"])),
        showlegend=False, height=240, margin=dict(l=10, r=30, t=44, b=10),
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def _placeholder() -> None:
    st.markdown(
        f'<div class="ct-card" style="text-align:center;padding:54px 24px;border-style:dashed;">'
        f'<div style="font-size:2rem;margin-bottom:8px">🧪</div>'
        f'<div class="ct-muted">Set the inputs on the left and press '
        f'<b>Run Simulation</b> to see the projected impact on this corridor.</div></div>',
        unsafe_allow_html=True,
    )


def render(state: RoadState, config) -> None:
    """Render the Simulator tab.

    Args:
        state: Current (live) twin state — cloned per run, never mutated.
        config: Parsed app config (unused directly; kept for signature parity).
    """
    st.caption("Changes apply to a cloned state — the live twin is never modified.")

    # Apply a queued reset before any widgets are instantiated this run.
    if st.session_state.pop("_sim_do_reset", False):
        st.session_state["sim_rainfall"] = 0.0
        st.session_state["sim_traffic"] = 0
        st.session_state["sim_capacity"] = 0
        st.session_state["sim_preset"] = "Custom"
        st.session_state["_sim_applied_preset"] = "Custom"

    corridors = state.corridors
    if not corridors:
        st.info("No corridor data available.")
        return

    col_ctrl, col_result = st.columns([4, 6], gap="medium")

    with col_ctrl:
        names = [c.name for c in corridors]
        sel = st.selectbox("Corridor", names, key="sim_corridor_select")
        corridor = corridors[names.index(sel)]
        cid = corridor.id

        st.session_state.setdefault("sim_rainfall", 0.0)
        st.session_state.setdefault("sim_traffic", 0)
        st.session_state.setdefault("sim_capacity", 0)

        preset = st.radio("Preset", list(PRESETS), key="sim_preset", horizontal=True)
        if st.session_state.get("_sim_applied_preset") != preset and PRESETS[preset] is not None:
            r, t, c = PRESETS[preset]
            st.session_state["sim_rainfall"] = r
            st.session_state["sim_traffic"] = t
            st.session_state["sim_capacity"] = c
        st.session_state["_sim_applied_preset"] = preset

        rainfall = st.slider("Rainfall delta", 0.0, 1.0, step=0.05, key="sim_rainfall")
        traffic = st.slider("Traffic increase (%)", 0, 100, step=5, key="sim_traffic")
        capacity = st.slider("Capacity reduction (%)", 0, 80, step=5, key="sim_capacity")

        run = st.button("Run Simulation", type="primary", width="stretch")
        reset = st.button("Reset", width="stretch")

        if reset:
            st.session_state.get("sim_states", {}).pop(cid, None)
            st.session_state.get("sim_drivers", {}).pop(cid, None)
            st.session_state["_sim_do_reset"] = True
            st.rerun()

        if run:
            scenario = _scenario(rainfall, traffic, capacity, preset)
            future_state = dl.run_simulation(state, scenario)
            st.session_state.setdefault("sim_states", {})[cid] = future_state
            st.session_state.setdefault("sim_drivers", {})[cid] = _compute_drivers(
                state, cid, rainfall, traffic, capacity
            )

    with col_result:
        future_state = st.session_state.get("sim_states", {}).get(cid)
        if future_state is None:
            _placeholder()
            return

        try:
            future = future_state.get_corridor(cid)
        except KeyError:
            _placeholder()
            return

        improved = future.umi >= corridor.umi
        border = ui.COLORS["success"] if improved else ui.COLORS["danger"]
        card_cur, card_fut = st.columns(2)
        with card_cur:
            st.markdown(_state_card(corridor, "Current State"), unsafe_allow_html=True)
        with card_fut:
            st.markdown(_state_card(future, "Future State", border=border, ref=corridor),
                        unsafe_allow_html=True)

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        _render_driver_chart(st.session_state.get("sim_drivers", {}).get(cid, []))
