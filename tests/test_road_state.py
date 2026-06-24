"""Tests that RoadState cloning never mutates the original (immutability contract)."""

from __future__ import annotations

from src.twin.road_state import RoadState


def test_model_copy_deep_is_independent(road_state: RoadState) -> None:
    """Mutating a deep copy must not affect the original at any nesting level."""
    original_temp = road_state.weather.temperature_c
    original_ratio = road_state.corridors[0].observed_congestion_ratio
    original_incident_count = len(road_state.corridors[0].incidents)

    clone = road_state.model_copy(deep=True)
    clone.weather.temperature_c = 99.0
    clone.corridors[0].observed_congestion_ratio = 5.0
    clone.corridors[0].incidents.clear()
    clone.network_umi = 1.0

    # Original is untouched.
    assert road_state.weather.temperature_c == original_temp
    assert road_state.corridors[0].observed_congestion_ratio == original_ratio
    assert len(road_state.corridors[0].incidents) == original_incident_count
    assert road_state.network_umi == 70.0


def test_clone_with_changes_applies_overrides(road_state: RoadState) -> None:
    """clone_with_changes returns a deep copy with top-level overrides applied."""
    clone = road_state.clone_with_changes(scenario_label="what-if")

    assert clone.scenario_label == "what-if"
    assert road_state.scenario_label == "baseline"  # original unchanged

    # Nested objects are distinct instances (deep copy).
    assert clone.weather is not road_state.weather
    assert clone.corridors[0] is not road_state.corridors[0]


def test_clone_with_changes_nested_mutation_is_isolated(road_state: RoadState) -> None:
    """Mutating nested fields of the clone does not leak into the original."""
    clone = road_state.clone_with_changes()
    clone.corridors[0].risk_score = 0.95

    assert road_state.corridors[0].risk_score == 0.3


def test_effective_congestion_prefers_observed(road_state: RoadState) -> None:
    """effective_congestion_ratio uses observed when present, else predicted."""
    corridor = road_state.corridors[0]
    assert corridor.effective_congestion_ratio == corridor.observed_congestion_ratio

    corridor.observed_congestion_ratio = None
    assert corridor.effective_congestion_ratio == corridor.predicted_congestion_ratio
