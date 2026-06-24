"""CityTwin — unified Streamlit dashboard.

A single dark-themed, four-tab app that fuses System A (the Bengaluru traffic/risk
digital twin under :mod:`src`) and System B (the vehicle-fleet platform under
:mod:`system_b`). This file is the thin entry point: it sets up the page, loads all
data once through :mod:`src.dashboard.data_loaders`, and delegates rendering to the
four ``*_tab`` modules. All shared visuals live in :mod:`src.dashboard.components`.

Run with::

    streamlit run app.py
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import streamlit as st

from src.dashboard import components as ui
from src.dashboard import data_loaders as dl
from src.dashboard import (
    fleet_tab,
    overview_tab,
    register_tab,
    simulator_tab,
    twin_tab,
    vehicle_tab,
)

_IST = timezone(timedelta(hours=5, minutes=30))

# --------------------------------------------------------------------------- #
# Page setup (set_page_config MUST be the first Streamlit call)
# --------------------------------------------------------------------------- #
st.set_page_config(layout="wide", page_title="CityTwin", page_icon="🏙")
ui.inject_theme()
dl.hydrate_secrets_into_env()

# --------------------------------------------------------------------------- #
# Header — app name left, live clock right (one line, no sidebar)
# --------------------------------------------------------------------------- #
now_ist = datetime.now(timezone.utc).astimezone(_IST)
st.markdown(
    f'<div class="ct-appbar">'
    f'<span class="title">CityTwin<span class="dot">.</span></span>'
    f'<span class="live">● Live · <b>{now_ist:%H:%M}</b> IST</span>'
    f'</div>',
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Load everything once
# --------------------------------------------------------------------------- #
live = dl.get_live_state()
state = live["data"]

twin = dl.build_twin()
config = twin["config"]

fleet = dl.load_fleet()
vehicles_df = fleet["vehicles"]
logs_df = fleet["usage"]
st.session_state["fleet_df"] = vehicles_df  # consumed by compliance_banner + Overview

incidents = dl.collect_incidents(state)

if live.get("error"):
    st.caption(f"⚠️ {live['error']}")

# Compliance banner runs on every render (dismissable, shared across tabs).
ui.compliance_banner()

# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["Overview", "Live Twin", "Simulator", "Fleet", "Register", "Vehicle"]
)

with tab1:
    overview_tab.render(state, vehicles_df, incidents, logs_df)

with tab2:
    twin_tab.render(state, config, incidents)

with tab3:
    simulator_tab.render(state, config)

with tab4:
    fleet_tab.render(vehicles_df, logs_df, fleet.get("source", "synthetic"))

with tab5:
    register_tab.render()

with tab6:
    vehicle_tab.render(vehicles_df, logs_df)
