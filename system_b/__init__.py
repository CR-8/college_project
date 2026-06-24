"""System B — Vehicle Registration & Intelligence Platform.

A self-contained Streamlit + Airtable + ML platform that collects vehicle data via
Airtable Forms, stores it in Airtable, derives operational metrics, trains regression
(maintenance cost) and classification (vehicle health) models, and exposes analytics.

Runs alongside System A (the Digital Twin) in the same repository but is fully
independent — its only intentional reuse is ``src.config.get_secret`` for `.env`/secret
resolution.
"""
