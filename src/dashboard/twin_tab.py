"""Live Twin tab — corridor detail, dark map and mobility radar.

Left: corridor picker + a key/value readout of the selected corridor's full
``CorridorState`` (and a Current vs Simulated comparison when a simulation has been
run on the Simulator tab). Right: a Folium dark map (real OSM edges when available,
coloured by congestion, with start/end markers and live incident markers) and a
Plotly radar of the five mobility sub-scores.
"""

from __future__ import annotations

import html
from datetime import timedelta, timezone

import plotly.graph_objects as go
import streamlit as st

from src.dashboard import components as ui
from src.dashboard import data_loaders as dl
from src.twin.road_state import CorridorState, RoadState

_IST = timezone(timedelta(hours=5, minutes=30))


# --------------------------------------------------------------------------- #
# Colour helpers
# --------------------------------------------------------------------------- #
def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _lerp(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> str:
    rgb = tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))
    return "#%02x%02x%02x" % rgb


def _congestion_gradient(idx: float) -> str:
    """Green → amber → red linear colour for a 0–1 congestion index."""
    idx = max(0.0, min(1.0, idx))
    g = _hex_to_rgb(ui.COLORS["success"])
    a = _hex_to_rgb(ui.COLORS["warning"])
    r = _hex_to_rgb(ui.COLORS["danger"])
    return _lerp(g, a, idx / 0.5) if idx <= 0.5 else _lerp(a, r, (idx - 0.5) / 0.5)


def _incident_icon_color(category: str) -> str:
    """Map an incident category to a Folium icon colour."""
    c = (category or "").lower()
    if "accident" in c:
        return "red"
    if "jam" in c or "queue" in c or "congestion" in c:
        return "orange"
    if "work" in c or "closed" in c or "closure" in c:
        return "gray"
    return "blue"


# --------------------------------------------------------------------------- #
# Left column readouts
# --------------------------------------------------------------------------- #
def _kv(key: str, value: str) -> str:
    return f'<div class="ct-row"><span class="k">{html.escape(key)}</span><span class="v">{value}</span></div>'


def _corridor_readout(corridor: CorridorState, state: RoadState) -> str:
    """Full key/value readout of a corridor's state (with units)."""
    idx = ui.congestion_index(corridor)
    rows = [
        _kv("Risk", f'<span style="color:{ui.risk_color(corridor.risk_level)}">'
                    f"{corridor.risk_level.upper()} ({corridor.risk_score:.2f})</span>"),
        _kv("UMI", f'<span style="color:{ui.umi_color(corridor.umi)}">{corridor.umi:.0f} / 100</span>'),
        _kv("Congestion index", f"{idx:.2f}  ·  ×{corridor.effective_congestion_ratio:.2f}"),
        _kv("Predicted volume", f"{corridor.predicted_volume:,.0f} veh/h"),
        _kv("Observed volume", f"{ui.observed_volume(corridor):,.0f} veh/h"),
        _kv("Live speed", f"{ui.live_speed_kmh(corridor):,.0f} km/h"),
        _kv("Free-flow speed", f"{corridor.free_flow_speed_kmh:,.0f} km/h"),
        _kv("Capacity", f"{corridor.capacity_vph:,.0f} veh/h"),
        _kv("Length", f"{corridor.length_km:.1f} km"),
        _kv("Traffic source", html.escape(corridor.traffic_source)),
        _kv("Incidents nearby", f"{len(corridor.incidents)}"),
        "<hr class='ct-hr'>",
        _kv("Weather", f"{ui.weather_icon(state.weather.condition, state.weather.precipitation_mm)} "
                       f"{state.weather.temperature_c:.0f}°C · {html.escape(state.weather.condition)}"),
        _kv("Precipitation", f"{state.weather.precipitation_mm:.1f} mm"),
        _kv("Wind", f"{state.weather.wind_speed_kmh:.0f} km/h"),
        _kv("Updated", f"{state.timestamp.astimezone(_IST):%H:%M:%S} IST"),
    ]
    return f'<div class="ct-card">{"".join(rows)}</div>'


def _compare_html(corridor: CorridorState, label: str, border: str | None = None) -> str:
    """Compact card of the four headline fields (for Current vs Simulated)."""
    style = f"border:1px solid {border};" if border else ""
    rows = [
        _kv("UMI", f'<span style="color:{ui.umi_color(corridor.umi)}">{corridor.umi:.0f}</span>'),
        _kv("Congestion", f"{ui.congestion_index(corridor):.2f}"),
        _kv("Risk", f'<span style="color:{ui.risk_color(corridor.risk_level)}">'
                    f"{corridor.risk_level.upper()}</span>"),
        _kv("Volume", f"{corridor.predicted_volume:,.0f}"),
    ]
    return (
        f'<div class="ct-card" style="{style}">'
        f'<div class="ct-kpi-label">{html.escape(label)}</div>{"".join(rows)}</div>'
    )


# --------------------------------------------------------------------------- #
# Right column: map + radar
# --------------------------------------------------------------------------- #
def _render_map(corridor: CorridorState) -> None:
    """Render the Folium dark map for the active corridor."""
    try:
        import folium  # noqa: PLC0415
        from streamlit_folium import st_folium  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        st.info(f"Map unavailable (folium not installed: {exc}).")
        return

    idx = ui.congestion_index(corridor)
    color = _congestion_gradient(idx)
    fmap = folium.Map(
        location=[corridor.center_lat, corridor.center_lon],
        zoom_start=13,
        tiles="cartodbdark_matter",
    )

    drawn = False
    graph = dl.load_road_graph(corridor.id)
    if graph is not None:
        try:
            from src.data.road_network import corridor_edges  # noqa: PLC0415

            edges = corridor_edges(graph)
            if edges is not None and len(edges):
                for geom in edges.geometry:
                    if geom is None:
                        continue
                    try:
                        coords = [(lat, lon) for lon, lat in geom.coords]
                    except Exception:  # noqa: BLE001 — skip non-LineString geometry.
                        continue
                    folium.PolyLine(coords, color=color, weight=3, opacity=0.85).add_to(fmap)
                drawn = True
        except Exception:  # noqa: BLE001 — fall back to a straight line.
            drawn = False

    if not drawn and corridor.start_lat is not None and corridor.end_lat is not None:
        folium.PolyLine(
            [(corridor.start_lat, corridor.start_lon), (corridor.end_lat, corridor.end_lon)],
            color=color, weight=6, opacity=0.85,
        ).add_to(fmap)

    if corridor.start_lat is not None:
        folium.CircleMarker(
            [corridor.start_lat, corridor.start_lon], radius=8, color=ui.COLORS["success"],
            fill=True, fill_color=ui.COLORS["success"], fill_opacity=1.0, popup="Start",
        ).add_to(fmap)
    if corridor.end_lat is not None:
        folium.CircleMarker(
            [corridor.end_lat, corridor.end_lon], radius=8, color=ui.COLORS["danger"],
            fill=True, fill_color=ui.COLORS["danger"], fill_opacity=1.0, popup="End",
        ).add_to(fmap)

    for inc in corridor.incidents:
        popup = f"{html.escape(inc.category)} · severity {inc.severity}"
        if inc.description:
            popup += f"<br>{html.escape(inc.description)}"
        folium.Marker(
            [inc.lat, inc.lon],
            icon=folium.Icon(color=_incident_icon_color(inc.category), icon="info-sign"),
            popup=folium.Popup(popup, max_width=260),
        ).add_to(fmap)

    st_folium(fmap, use_container_width=True, height=550, key=f"twin_map_{corridor.id}")


def _render_radar(corridor: CorridorState, state: RoadState) -> None:
    """Render the mobility sub-score radar for the active corridor."""
    sub = ui.corridor_subscores(corridor, ui.state_weather_score(state))
    labels = list(sub.keys())
    values = list(sub.values())
    fig = go.Figure(
        go.Scatterpolar(
            r=values + [values[0]],
            theta=labels + [labels[0]],
            fill="toself",
            line=dict(color=ui.COLORS["accent"]),
            fillcolor="rgba(75,159,255,0.30)",
            hovertemplate="%{theta}: %{r:.2f}<extra></extra>",
        )
    )
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 1], tickvals=[0.25, 0.5, 0.75, 1.0])))
    ui.apply_plotly_theme(fig)
    fig.update_layout(
        title=dict(text=f"Mobility Profile — {corridor.name}", x=0.02, xanchor="left",
                   font=dict(size=14, color=ui.COLORS["text"])),
        showlegend=False, height=340,
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def render(state: RoadState, config, incidents) -> None:
    """Render the Live Twin tab.

    Args:
        state: Current twin state with the featured corridors.
        config: Parsed app config (unused directly; kept for signature parity).
        incidents: Unique incident markers (unused here; the map uses per-corridor).
    """
    if not state.corridors:
        st.info("No corridor data available.")
        return

    col_left, col_right = st.columns([3, 7], gap="medium")

    with col_left:
        names = [c.name for c in state.corridors]
        ids = [c.id for c in state.corridors]
        active_id = st.session_state.get("active_corridor", ids[0])
        if active_id not in ids:
            active_id = ids[0]
        choice = st.selectbox("Corridor", names, index=ids.index(active_id), key="twin_corridor_select")
        active = state.corridors[names.index(choice)]
        st.session_state["active_corridor"] = active.id

        sim_states = st.session_state.get("sim_states", {})
        sim_state = sim_states.get(active.id)
        if sim_state is not None:
            st.markdown("<div class='ct-kpi-label'>Current vs Simulated</div>", unsafe_allow_html=True)
            sub_a, sub_b = st.columns(2)
            try:
                sim_corridor = sim_state.get_corridor(active.id)
            except KeyError:
                sim_corridor = None
            with sub_a:
                st.markdown(_compare_html(active, "Current"), unsafe_allow_html=True)
            with sub_b:
                if sim_corridor is not None:
                    border = (ui.COLORS["success"] if sim_corridor.umi >= active.umi
                              else ui.COLORS["danger"])
                    st.markdown(_compare_html(sim_corridor, "Simulated", border),
                                unsafe_allow_html=True)
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        st.markdown(_corridor_readout(active, state), unsafe_allow_html=True)

    with col_right:
        _render_map(active)
        _render_radar(active, state)
