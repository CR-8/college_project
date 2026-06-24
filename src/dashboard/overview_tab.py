"""Overview tab — network KPIs + three corridor cards.

Operational snapshot only: the network Urban Mobility Index, the worst corridor,
fleet health, live incident count, and a compact card per corridor (live speed,
predicted vs observed volume, weather, a congestion bar and UMI). No ML metrics.
"""

from __future__ import annotations

import html
from collections import Counter
from datetime import timedelta, timezone

import pandas as pd
import streamlit as st

from src.dashboard import camera
from src.dashboard import components as ui
from src.dashboard import data_loaders as dl
from src.twin.road_state import IncidentMarker, RoadState

_IST = timezone(timedelta(hours=5, minutes=30))


def _ist(ts) -> str:
    """Format a tz-aware timestamp as ``HH:MM:SS`` IST."""
    try:
        return ts.astimezone(_IST).strftime("%H:%M:%S")
    except Exception:  # noqa: BLE001
        return "—"


def _fleet_health_pct(vehicles_df: pd.DataFrame | None) -> float | None:
    """Percentage of vehicles whose health status is GOOD, or ``None`` if unknown."""
    if vehicles_df is None or vehicles_df.empty:
        return None
    col = "health_status" if "health_status" in vehicles_df.columns else None
    if col is None:
        return None
    status = vehicles_df[col].astype(str).str.upper().str.replace("-", "_")
    return 100.0 * (status == "GOOD").mean()


def _corridor_card_html(corridor, state: RoadState) -> str:
    """Build the HTML for one corridor card."""
    c = ui.COLORS
    idx = ui.congestion_index(corridor)
    bar_color = ui.congestion_bar_color(idx)
    risk = str(corridor.risk_level).upper()
    badge = ui.badge_html(f"{risk} RISK", ui.risk_color(corridor.risk_level))
    icon = ui.weather_icon(state.weather.condition, state.weather.precipitation_mm)
    speed = ui.live_speed_kmh(corridor)
    obs = ui.observed_volume(corridor)

    def row(k: str, v: str) -> str:
        return f'<div class="ct-row"><span class="k">{k}</span><span class="v">{v}</span></div>'

    return (
        f'<div class="ct-card">'
        f'<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px">'
        f'<div><div style="font-weight:750;font-size:1.02rem;line-height:1.2">'
        f'{html.escape(corridor.name)}</div>'
        f'<div class="ct-kpi-caption" style="margin-top:2px">'
        f'{corridor.length_km:.0f} km · cap {corridor.capacity_vph:,.0f}/h</div></div>'
        f'{badge}</div>'
        f'<hr class="ct-hr">'
        f'{row("Live speed", f"{speed:,.0f} km/h")}'
        f'{row("Predicted vol", f"{corridor.predicted_volume:,.0f} veh/h")}'
        f'{row("Observed vol", f"{obs:,.0f} veh/h")}'
        f'{row("Weather", f"{icon} {state.weather.temperature_c:.0f}°C · {html.escape(state.weather.condition)}")}'
        f'<hr class="ct-hr">'
        f'<div class="ct-bar"><span style="width:{idx * 100:.0f}%;background:{bar_color}"></span></div>'
        f'<div class="ct-row"><span class="k">Congestion {idx * 100:.0f}% · ×{corridor.effective_congestion_ratio:.2f}</span>'
        f'<span class="v" style="color:{ui.umi_color(corridor.umi)}">UMI {corridor.umi:.0f}</span></div>'
        f'<div class="ct-kpi-caption">Last updated: {_ist(state.timestamp)} IST · {html.escape(corridor.traffic_source)}</div>'
        f'</div>'
    )


def render(
    state: RoadState,
    vehicles_df: pd.DataFrame | None,
    incidents: list[IncidentMarker],
    logs_df=None,
) -> None:
    """Render the Overview tab.

    Args:
        state: The current (live) twin state with the corridors.
        vehicles_df: Enriched fleet frame (for the fleet-health KPI + ANPR analytics).
        incidents: Unique live incident markers across corridors.
        logs_df: Usage-logs frame (passed through to the ANPR vehicle analytics).
    """
    head_l, head_r = st.columns([0.75, 0.25])
    with head_l:
        st.markdown("#### Network overview")
    with head_r:
        if st.button("🔄 Refresh live data", key="overview_refresh", width="stretch"):
            dl.get_live_state.clear()   # cache_resource — clear surgically
            dl.load_fleet.clear()
            st.rerun()

    # ---- Live ANPR camera ---------------------------------------------- #
    with st.container(border=True):
        camera.render_camera(vehicles_df, logs_df)

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    # ---- Row 1: four KPI cards ----------------------------------------- #
    corridors = state.corridors
    k1, k2, k3, k4 = st.columns(4)

    with k1:
        ui.render_kpi(
            "Urban Mobility Index",
            f"{state.network_umi:.0f}",
            caption="0–100 · network average",
            color=ui.umi_color(state.network_umi),
        )

    with k2:
        if corridors:
            worst = max(corridors, key=ui.congestion_index)
            widx = ui.congestion_index(worst)
            ui.render_kpi(
                "Worst Congestion",
                f"{widx * 100:.0f}%",
                caption=f"{worst.name}  ·  ×{worst.effective_congestion_ratio:.2f}",
                color=ui.congestion_bar_color(widx),
            )
        else:
            ui.render_kpi("Worst Congestion", "—")

    with k3:
        pct = _fleet_health_pct(vehicles_df)
        if pct is None:
            ui.render_kpi("Fleet Health", "—", caption="no fleet data")
        else:
            color = ui.COLORS["success"] if pct >= 70 else (
                ui.COLORS["warning"] if pct >= 40 else ui.COLORS["danger"]
            )
            ui.render_kpi(
                "Fleet Health", f"{pct:.0f}%",
                caption="vehicles in GOOD condition", color=color,
            )

    with k4:
        counts = Counter(inc.category for inc in incidents)
        if incidents:
            breakdown = " · ".join(f"{n} {cat}" for cat, n in counts.most_common(3))
        else:
            breakdown = "no active incidents"
        ui.render_kpi(
            "Active Incidents",
            f"{len(incidents)}",
            caption=breakdown,
            color=ui.COLORS["danger"] if incidents else ui.COLORS["muted"],
        )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    # ---- Row 2: corridor cards (responsive grid for many corridors) ---- #
    if not corridors:
        st.info("No corridor data available.")
        return
    st.markdown(f"<div class='ct-kpi-label'>Corridors ({len(corridors)})</div>",
                unsafe_allow_html=True)
    per_row = 4
    for start in range(0, len(corridors), per_row):
        chunk = corridors[start:start + per_row]
        cols = st.columns(per_row, gap="medium")
        for col, corridor in zip(cols, chunk):
            with col:
                st.markdown(_corridor_card_html(corridor, state), unsafe_allow_html=True)
