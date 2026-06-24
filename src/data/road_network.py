"""OSMnx road-network loading + folium rendering for the Twin Map.

OSMnx is heavy (and can be awkward to install on Windows). It's therefore imported
lazily and treated as optional: when available, real OSM road geometry is drawn per
corridor; when not, the map degrades to straight start->end corridor lines. Either
way the map renders, colour-coded by congestion, with TomTom incident markers.
"""

from __future__ import annotations

import logging
from typing import Any

import folium

from src.config import AppConfig, CorridorConfig
from src.twin.road_state import CorridorState, RoadState

logger = logging.getLogger(__name__)


def _osmnx() -> Any | None:
    """Import osmnx lazily; return the module or ``None`` if unavailable."""
    try:
        import osmnx as ox  # noqa: PLC0415 — optional heavy dependency.

        return ox
    except Exception as exc:  # noqa: BLE001 — osmnx/GDAL not installed.
        logger.warning("osmnx unavailable (%s); map will use straight corridor lines", exc)
        return None


def load_corridor_graph(corridor: CorridorConfig) -> Any | None:
    """Load the drivable OSM graph around a corridor center, or ``None``.

    Uses the current OSMnx interface (``graph_from_point``). Cache this at the app
    layer with ``st.cache_resource`` — it makes a network call to Overpass.

    Args:
        corridor: Corridor whose center/radius defines the query.

    Returns:
        A networkx graph, or ``None`` if osmnx is unavailable or the query fails.
    """
    ox = _osmnx()
    if ox is None:
        return None
    try:
        return ox.graph_from_point(
            (corridor.center.lat, corridor.center.lon),
            dist=corridor.radius_m,
            network_type="drive",
        )
    except Exception as exc:  # noqa: BLE001 — Overpass hiccup must not crash UI.
        logger.warning("graph_from_point failed for %s (%s)", corridor.id, exc)
        return None


def corridor_edges(graph: Any) -> Any | None:
    """Return the edges GeoDataFrame for a graph via the current OSMnx interface.

    Args:
        graph: A networkx graph from :func:`load_corridor_graph`.

    Returns:
        An edges GeoDataFrame, or ``None`` on failure.
    """
    ox = _osmnx()
    if ox is None or graph is None:
        return None
    try:
        return ox.graph_to_gdfs(graph, nodes=False)
    except Exception as exc:  # noqa: BLE001
        logger.warning("graph_to_gdfs failed (%s)", exc)
        return None


def congestion_color(ratio: float) -> str:
    """Map a congestion ratio to a traffic-light colour + label.

    Returns a hex colour string for folium. Use :func:`congestion_label`
    for the human-readable label (text alternative for colour-blind users).

    Args:
        ratio: Congestion ratio (1.0 = free flow).

    Returns:
        A folium-compatible colour string.
    """
    if ratio >= 2.0:
        return "#d7191c"  # red: heavily congested
    if ratio >= 1.5:
        return "#fdae61"  # orange: congested
    if ratio >= 1.2:
        return "#ffd34e"  # yellow: building up
    return "#1a9641"  # green: free flowing


def congestion_label(ratio: float) -> str:
    """Human-readable congestion label (colorblind-safe text alternative)."""
    if ratio >= 2.0:
        return "Heavy congestion"
    if ratio >= 1.5:
        return "Congested"
    if ratio >= 1.2:
        return "Building up"
    return "Free flow"


def _incident_color(severity: int) -> str:
    """Map TomTom magnitudeOfDelay to a marker colour."""
    return {0: "gray", 1: "blue", 2: "orange", 3: "red", 4: "darkred"}.get(
        severity, "purple"
    )


def build_twin_map(
    state: RoadState,
    config: AppConfig,
    graphs: dict[str, Any] | None = None,
) -> folium.Map:
    """Render the digital twin as a folium map.

    Draws each corridor coloured by its effective congestion ratio (real OSM geometry
    if ``graphs`` are supplied, else straight start->end lines), overlays live TomTom
    incident markers, and adds a legend.

    Args:
        state: The state to visualise.
        config: App config (for city center + corridor geometry).
        graphs: Optional ``{corridor_id: networkx graph}`` for real road geometry.

    Returns:
        A folium ``Map`` ready to embed with ``st_folium``.
    """
    fmap = folium.Map(
        location=[config.city.center.lat, config.city.center.lon],
        zoom_start=12,
        tiles="cartodbpositron",
    )
    graphs = graphs or {}

    corridor_cfg = {c.id: c for c in config.corridors}
    for corridor in state.corridors:
        color = congestion_color(corridor.effective_congestion_ratio)
        tooltip = (
            f"{corridor.name}<br>"
            f"Congestion x{corridor.effective_congestion_ratio:.2f} "
            f"({corridor.traffic_source})<br>"
            f"Risk: {corridor.risk_level} ({corridor.risk_score:.2f})<br>"
            f"UMI: {corridor.umi:.0f}"
        )
        graph = graphs.get(corridor.id)
        drawn = False
        if graph is not None:
            drawn = _draw_graph_corridor(fmap, graph, color, tooltip)
        if not drawn:
            _draw_straight_corridor(fmap, corridor, corridor_cfg.get(corridor.id), color, tooltip)

        folium.CircleMarker(
            location=[corridor.center_lat, corridor.center_lon],
            radius=7,
            color=color,
            fill=True,
            fill_opacity=0.9,
            tooltip=tooltip,
        ).add_to(fmap)

    _add_incident_markers(fmap, state)
    _add_legend(fmap)
    return fmap


def _draw_graph_corridor(
    fmap: folium.Map, graph: Any, color: str, tooltip: str
) -> bool:
    """Draw real OSM edge geometry for a corridor. Returns True on success."""
    edges = corridor_edges(graph)
    if edges is None or len(edges) == 0:
        return False
    try:
        for geom in edges.geometry:
            if geom is None:
                continue
            coords = [(lat, lon) for lon, lat in geom.coords]
            folium.PolyLine(
                coords, color=color, weight=3, opacity=0.6, tooltip=tooltip
            ).add_to(fmap)
        return True
    except Exception as exc:  # noqa: BLE001 — fall back to straight line.
        logger.debug("Edge rendering failed (%s)", exc)
        return False


def _draw_straight_corridor(
    fmap: folium.Map,
    corridor: CorridorState,
    cfg: CorridorConfig | None,
    color: str,
    tooltip: str,
) -> None:
    """Draw a straight start->end line for a corridor (osmnx-free fallback)."""
    if corridor.start_lat is not None and corridor.end_lat is not None:
        folium.PolyLine(
            [
                (corridor.start_lat, corridor.start_lon),
                (corridor.end_lat, corridor.end_lon),
            ],
            color=color,
            weight=6,
            opacity=0.8,
            tooltip=tooltip,
        ).add_to(fmap)


def _add_incident_markers(fmap: folium.Map, state: RoadState) -> None:
    """Overlay live TomTom incident markers (deduplicated by id)."""
    seen: set[str] = set()
    group = folium.FeatureGroup(name="Live incidents (TomTom)")
    for corridor in state.corridors:
        for inc in corridor.incidents:
            if inc.id in seen:
                continue
            seen.add(inc.id)
            folium.Marker(
                location=[inc.lat, inc.lon],
                icon=folium.Icon(color=_incident_color(inc.severity), icon="warning-sign"),
                tooltip=f"{inc.category}: {inc.description or 'incident'}",
            ).add_to(group)
    group.add_to(fmap)


def _add_legend(fmap: folium.Map) -> None:
    """Add a small fixed HTML legend for the congestion colour scale."""
    legend_html = """
    <div style="position: fixed; bottom: 24px; left: 24px; z-index: 1000;
                background: white; padding: 10px 12px; border-radius: 6px;
                box-shadow: 0 1px 4px rgba(0,0,0,0.3); font-size: 12px;">
      <b>Congestion</b><br>
      <span style="color:#1a9641;">&#9632;</span> Free flow (&lt;1.2x)<br>
      <span style="color:#ffd34e;">&#9632;</span> Building (1.2-1.5x)<br>
      <span style="color:#fdae61;">&#9632;</span> Congested (1.5-2x)<br>
      <span style="color:#d7191c;">&#9632;</span> Heavy (&ge;2x)
    </div>
    """
    fmap.get_root().html.add_child(folium.Element(legend_html))
