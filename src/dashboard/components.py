"""Shared UI primitives for the CityTwin 4-tab dashboard.

This module is the single source of truth for the look of the dashboard:

* :data:`COLORS` — the colour system. No tab hard-codes a hex value; everything
  references this dict (or the ``*_color`` helpers derived from it).
* :func:`inject_theme` — the one dark-theme CSS block (called once from ``app.py``).
* :func:`apply_plotly_theme` — themes any Plotly figure in place.
* :func:`render_kpi` — the styled dark KPI card (used instead of bare ``st.metric``).
* :func:`status_color` — maps a status word to a success/warning/danger hex.
* :func:`compliance_banner` — the dismissable FC/PUC/Insurance expiry banner.

It also holds the small, deterministic adapters that translate the real (nested)
``RoadState``/``CorridorState`` model into the 0–1 quantities the cards and the
radar chart visualise — ``congestion_index``, ``observed_volume``,
``live_speed_kmh`` and :func:`corridor_subscores` (TPS/SPS/IES/EIS/RS).
"""

from __future__ import annotations

import html
import os
from typing import Any

import pandas as pd
import streamlit as st

from src.twin.road_state import CorridorState
from src.twin.scoring import weather_penalty

# --------------------------------------------------------------------------- #
# Colour system — the ONLY place hex values are defined (exact spec values).
# --------------------------------------------------------------------------- #
COLORS: dict[str, str] = {
    "bg_page": "#0E1117",
    "bg_card": "#1C2333",
    "bg_input": "#161B27",
    "accent": "#4B9FFF",
    "success": "#00C49A",
    "warning": "#FFB347",
    "danger": "#FF4B4B",
    "text": "#E8EAF0",
    "muted": "#6B7280",
    "border": "rgba(255,255,255,0.07)",
}


# --------------------------------------------------------------------------- #
# Secrets
# --------------------------------------------------------------------------- #
def get_secret(key: str) -> str | None:
    """Read a secret from ``st.secrets`` first, falling back to ``os.environ``.

    Streamlit Cloud injects ``st.secrets`` from ``secrets.toml``; locally the
    project's ``.env`` is auto-loaded into ``os.environ`` by :mod:`src.config`.
    A missing key returns ``None`` so callers can degrade gracefully.
    """
    try:
        value = st.secrets[key]  # type: ignore[index]
        if value:
            return str(value)
    except Exception:  # noqa: BLE001 — no secrets.toml configured locally.
        pass
    return os.environ.get(key)


# --------------------------------------------------------------------------- #
# Dark theme (one CSS block, injected once from app.py)
# --------------------------------------------------------------------------- #
def inject_theme() -> None:
    """Inject the dark-theme CSS. Call once, right after ``set_page_config``."""
    c = COLORS
    css = f"""
    <style>
      .stApp {{ background: {c['bg_page']}; color: {c['text']}; }}
      .block-container {{ padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1500px; }}
      #MainMenu, footer {{ visibility: hidden; }}
      header[data-testid="stHeader"] {{ background: transparent; }}

      h1, h2, h3, h4, h5 {{ color: {c['text']}; letter-spacing: -0.01em; }}
      .stMarkdown, p, span, label, li {{ color: {c['text']}; }}
      .ct-muted {{ color: {c['muted']}; }}

      /* ---- Inputs / widgets ---- */
      [data-baseweb="input"], [data-baseweb="select"] > div, textarea,
      .stTextInput input, .stNumberInput input, .stDateInput input {{
        background: {c['bg_input']} !important; color: {c['text']} !important;
        border-color: {c['border']} !important;
      }}
      .stSlider [data-baseweb="slider"] {{ padding-top: 4px; }}

      /* ---- Tabs ---- */
      .stTabs [data-baseweb="tab-list"] {{
        gap: 4px; background: {c['bg_input']}; padding: 6px;
        border-radius: 12px; border: 1px solid {c['border']};
      }}
      .stTabs [data-baseweb="tab"] {{
        height: 42px; border-radius: 9px; padding: 0 18px; background: transparent;
        color: {c['muted']}; font-weight: 600; font-size: 0.95rem;
      }}
      .stTabs [aria-selected="true"] {{
        background: rgba(75,159,255,0.14) !important; color: {c['accent']} !important;
        box-shadow: inset 0 0 0 1px {c['accent']};
      }}

      /* ---- Cards ---- */
      .ct-card {{
        background: {c['bg_card']}; border: 1px solid {c['border']};
        border-radius: 12px; padding: 16px 18px; height: 100%;
      }}
      .ct-kpi-label {{
        font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em;
        color: {c['muted']}; font-weight: 700; margin: 0 0 6px 0;
      }}
      .ct-kpi-value {{ font-size: 1.9rem; font-weight: 750; line-height: 1.1; }}
      .ct-kpi-caption {{ font-size: 0.72rem; color: {c['muted']}; margin-top: 6px; }}

      .ct-hr {{ border: none; border-top: 1px solid {c['border']}; margin: 12px 0; }}
      .ct-row {{ display: flex; justify-content: space-between; font-size: 0.86rem;
                 margin: 3px 0; }}
      .ct-row .k {{ color: {c['muted']}; }}
      .ct-row .v {{ color: {c['text']}; font-weight: 600; }}

      /* progress / congestion bar */
      .ct-bar {{ height: 8px; border-radius: 5px; background: {c['bg_input']};
                 overflow: hidden; margin: 8px 0 4px; }}
      .ct-bar > span {{ display: block; height: 100%; border-radius: 5px; }}

      /* badges / pills */
      .ct-badge {{ display: inline-block; padding: 2px 10px; border-radius: 999px;
                   font-size: 0.72rem; font-weight: 700; letter-spacing: 0.02em; }}

      /* buttons / dataframe chrome */
      .stButton > button, .stDownloadButton > button {{
        border-radius: 9px; font-weight: 650; border: 1px solid {c['border']};
      }}
      [data-testid="stDataFrame"] {{ border: 1px solid {c['border']}; border-radius: 10px; }}

      /* header strip */
      .ct-appbar {{ display: flex; align-items: baseline; justify-content: space-between;
                    margin-bottom: 2px; }}
      .ct-appbar .title {{ font-size: 1.55rem; font-weight: 800; letter-spacing: -0.02em; }}
      .ct-appbar .title .dot {{ color: {c['accent']}; }}
      .ct-appbar .live {{ color: {c['muted']}; font-size: 0.85rem; font-weight: 600; }}
      .ct-appbar .live b {{ color: {c['success']}; }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Plotly theme
# --------------------------------------------------------------------------- #
def apply_plotly_theme(fig: Any) -> None:
    """Apply the dark theme to a Plotly figure **in place** (returns ``None``).

    Sets transparent paper/plot backgrounds, the text font colour and the grid
    colour. Safe for both cartesian and polar (radar) figures. Call this on every
    figure before passing it to ``st.plotly_chart``.
    """
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=COLORS["text"], family="Inter, Segoe UI, system-ui, sans-serif", size=12),
        margin=dict(l=14, r=14, t=44, b=14),
        hoverlabel=dict(bgcolor=COLORS["bg_card"], font_size=12, font_color=COLORS["text"]),
    )
    fig.update_xaxes(
        gridcolor=COLORS["border"], zerolinecolor=COLORS["border"],
        linecolor=COLORS["border"], tickfont=dict(color=COLORS["muted"]),
    )
    fig.update_yaxes(
        gridcolor=COLORS["border"], zerolinecolor=COLORS["border"],
        linecolor=COLORS["border"], tickfont=dict(color=COLORS["muted"]),
    )
    try:  # polar (radar) figures only — harmless no-op otherwise.
        fig.update_polars(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(gridcolor=COLORS["border"], linecolor=COLORS["border"],
                            tickfont=dict(color=COLORS["muted"])),
            angularaxis=dict(gridcolor=COLORS["border"], linecolor=COLORS["border"],
                             tickfont=dict(color=COLORS["text"])),
        )
    except Exception:  # noqa: BLE001
        pass


# --------------------------------------------------------------------------- #
# KPI card
# --------------------------------------------------------------------------- #
def render_kpi(label: str, value: str, caption: str = "", color: str | None = None) -> None:
    """Render a styled dark KPI card via ``st.markdown`` HTML.

    Args:
        label: Upper-cased small label.
        value: Pre-formatted main value (already a string).
        caption: Optional small grey caption under the value.
        color: Optional hex override for the value text colour.
    """
    value_color = color or COLORS["text"]
    caption_html = (
        f'<div class="ct-kpi-caption">{html.escape(caption)}</div>' if caption else ""
    )
    st.markdown(
        f'<div class="ct-card">'
        f'<div class="ct-kpi-label">{html.escape(label)}</div>'
        f'<div class="ct-kpi-value" style="color:{value_color}">{value}</div>'
        f'{caption_html}</div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Status → colour
# --------------------------------------------------------------------------- #
def status_color(value: str) -> str:
    """Map a status word to a colour.

    GOOD / LOW / OK / VALID → success; MEDIUM / MODERATE / NEEDS-SERVICE /
    DUE-SOON / EXPIRING → warning; HIGH / CRITICAL / EXPIRED → danger; else muted.
    """
    key = str(value).strip().upper().replace("-", "_").replace(" ", "_")
    if key in {"GOOD", "LOW", "OK", "VALID"}:
        return COLORS["success"]
    if key in {"MEDIUM", "MODERATE", "NEEDS_SERVICE", "DUE_SOON", "EXPIRING", "WARNING"}:
        return COLORS["warning"]
    if key in {"HIGH", "CRITICAL", "EXPIRED", "DANGER"}:
        return COLORS["danger"]
    return COLORS["muted"]


def badge_html(text: str, color: str) -> str:
    """Return HTML for a coloured status pill (used in corridor cards)."""
    return (
        f'<span class="ct-badge" style="background:{_alpha(color, 0.16)};color:{color};'
        f'border:1px solid {_alpha(color, 0.45)}">{html.escape(text)}</span>'
    )


def _alpha(hex_color: str, alpha: float) -> str:
    """Convert ``#RRGGBB`` to ``rgba(...)`` (passes ``rgb*()`` through unchanged)."""
    if hex_color.startswith("rgb"):
        return hex_color
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return hex_color
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


# --------------------------------------------------------------------------- #
# RoadState adapters — derive the spec's 0–1 quantities from the real model
# --------------------------------------------------------------------------- #
def congestion_index(corridor: CorridorState) -> float:
    """A 0–1 congestion index from the effective congestion ratio (≥1.0).

    ``0`` = free flow, approaching ``1`` = severe. Defined as ``1 - 1/ratio`` so it
    moves monotonically with the ratio and stays bounded.
    """
    ratio = max(1.0, corridor.effective_congestion_ratio)
    return min(1.0, max(0.0, 1.0 - 1.0 / ratio))


def observed_volume(corridor: CorridorState) -> float:
    """Estimate observed volume (veh/h) by inverting the BPR ratio at capacity.

    ``ratio = 1 + 0.15 * (v/cap)**4``  ⇒  ``v = cap * ((ratio-1)/0.15) ** (1/4)``.
    Falls back to the predicted volume when there is no live observed ratio.
    """
    if corridor.observed_congestion_ratio is None:
        return corridor.predicted_volume
    ratio = max(1.0, corridor.observed_congestion_ratio)
    return corridor.capacity_vph * ((ratio - 1.0) / 0.15) ** 0.25


def live_speed_kmh(corridor: CorridorState) -> float:
    """Live corridor speed (km/h): from live travel time if available, else derived.

    Uses ``length_km / live_duration_h`` when a live duration is present; otherwise
    scales the free-flow speed down by the effective congestion ratio.
    """
    if corridor.live_duration_s and corridor.live_duration_s > 0:
        return corridor.length_km / (corridor.live_duration_s / 3600.0)
    return corridor.free_flow_speed_kmh / max(1.0, corridor.effective_congestion_ratio)


def congestion_bar_color(index_0_1: float) -> str:
    """Colour the congestion bar: success < 0.4 · warning 0.4–0.7 · danger > 0.7."""
    if index_0_1 < 0.4:
        return COLORS["success"]
    if index_0_1 <= 0.7:
        return COLORS["warning"]
    return COLORS["danger"]


def umi_color(umi_0_100: float) -> str:
    """Colour a UMI value (0–100): success ≥ 70 · warning 40–70 · danger < 40."""
    if umi_0_100 >= 70:
        return COLORS["success"]
    if umi_0_100 >= 40:
        return COLORS["warning"]
    return COLORS["danger"]


def risk_color(level: str) -> str:
    """Colour for a bucketed risk level (low / moderate / high)."""
    return status_color(level)


def weather_icon(condition: str, precipitation_mm: float) -> str:
    """Pick a weather emoji from condition text + precipitation."""
    cond = (condition or "").lower()
    if "thunder" in cond or "storm" in cond:
        return "⛈️"
    if precipitation_mm and precipitation_mm > 0.2:
        return "🌧️"
    if "rain" in cond or "drizzle" in cond or "shower" in cond:
        return "🌧️"
    if "snow" in cond:
        return "❄️"
    if "fog" in cond or "overcast" in cond or "cloud" in cond:
        return "☁️"
    return "☀️"


# --------------------------------------------------------------------------- #
# UMI sub-scores (TPS / SPS / IES / EIS / RS) — the radar / "what drove change"
# --------------------------------------------------------------------------- #
SUBSCORE_LABELS: dict[str, str] = {
    "TPS": "Traffic Performance",
    "SPS": "Safety Performance",
    "IES": "Infrastructure Efficiency",
    "EIS": "Environmental Impact",
    "RS": "Reliability",
}


def corridor_subscores(corridor: CorridorState, weather_score: float) -> dict[str, float]:
    """Decompose a corridor's mobility into five 0–1 sub-scores (1.0 = best).

    Adapted from the spec's formulas to the real model's fields::

        TPS = 1 - congestion_index            (free flow → 1)
        SPS = 1 - risk_score
        IES = min(1, capacity / (observed_volume + 1e-6))
        EIS = 1 - weather_score               (benign weather → 1)
        RS  = 1.0                             (reliability baseline)

    Args:
        corridor: A scored corridor.
        weather_score: Network weather penalty in ``[0, 1]``.

    Returns:
        ``{"TPS":.., "SPS":.., "IES":.., "EIS":.., "RS":..}`` each in ``[0, 1]``.
    """
    tps = max(0.0, 1.0 - congestion_index(corridor))
    sps = max(0.0, 1.0 - min(1.0, corridor.risk_score))
    ies = min(1.0, corridor.capacity_vph / (observed_volume(corridor) + 1e-6))
    eis = max(0.0, 1.0 - min(1.0, weather_score))
    return {
        "TPS": round(tps, 3),
        "SPS": round(sps, 3),
        "IES": round(ies, 3),
        "EIS": round(eis, 3),
        "RS": 1.0,
    }


def state_weather_score(state: Any) -> float:
    """Network weather penalty in ``[0, 1]`` for a ``RoadState`` (thin wrapper)."""
    return weather_penalty(state.weather.precipitation_mm, state.weather.wind_speed_kmh)


# --------------------------------------------------------------------------- #
# Compliance banner (reads session_state['fleet_df']; dismissable)
# --------------------------------------------------------------------------- #
_COMPLIANCE_DAY_COLS = (
    "remaining_fitness_days",
    "remaining_puc_days",
    "remaining_insurance_days",
)


def _expiring_within(vehicles: pd.DataFrame, within_days: int) -> int:
    """Count vehicles whose FC/PUC/Insurance expires in under ``within_days`` days."""
    present = [c for c in _COMPLIANCE_DAY_COLS if c in vehicles.columns]
    if not present:
        return 0
    mask = pd.Series(False, index=vehicles.index)
    for col in present:
        days = pd.to_numeric(vehicles[col], errors="coerce")
        mask = mask | (days < within_days)  # includes already-expired (negative)
    return int(mask.sum())


def compliance_banner(within_days: int = 7) -> None:
    """Warn if any fleet vehicle has FC/PUC/Insurance expiring within ``within_days``.

    Reads ``st.session_state['fleet_df']`` (populated by ``app.py``). If a match is
    found and the banner has not been dismissed, shows an ``st.warning`` with a
    Dismiss button that sets ``st.session_state['alert_dismissed'] = True`` so the
    banner stays hidden across tabs for the session.
    """
    if st.session_state.get("alert_dismissed"):
        return
    vehicles = st.session_state.get("fleet_df")
    if vehicles is None or getattr(vehicles, "empty", True):
        return
    count = _expiring_within(vehicles, within_days)
    if count == 0:
        return
    col_msg, col_btn = st.columns([0.88, 0.12])
    with col_msg:
        st.warning(
            f"⚠️ {count} vehicle(s) have FC / PUC / Insurance expiring within "
            f"{within_days} days — see the Fleet tab."
        )
    with col_btn:
        if st.button("Dismiss", key="dismiss_compliance_banner", width="stretch"):
            st.session_state["alert_dismissed"] = True
            st.rerun()
