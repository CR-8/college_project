"""CityTwin unified dashboard package.

A single-page, six-tab Streamlit UI that fuses System A (the traffic/risk digital
twin under :mod:`src`) and System B (the vehicle fleet platform under
:mod:`system_b`). ``app.py`` at the project root is the thin entrypoint; all
rendering logic lives in the ``*_tab`` modules and all data access in
:mod:`src.dashboard.data_loaders`. Shared UI primitives (the colour system,
styled cards, the dark Plotly theme, the compliance banner and the Ask-the-Twin
panel) live in :mod:`src.dashboard.components`.
"""

from __future__ import annotations

__all__ = [
    "components",
    "data_loaders",
]
