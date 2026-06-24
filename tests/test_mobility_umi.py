"""Tests for the UMI / BPR / weather scoring formulas."""

from __future__ import annotations

import pytest

from src.agents.mobility_agent import MobilityAgent
from src.twin.scoring import (
    MobilityWeights,
    bpr_congestion_ratio,
    urban_mobility_index,
    weather_penalty,
)


def test_umi_known_value() -> None:
    """UMI for a worked example with default weights (0.5/0.3/0.2).

    congestion_ratio=2.0 -> congestion_component = 1/2 = 0.5
    risk_score=0.2       -> risk_component       = 0.8
    weather_pen=0.0      -> weather_component    = 1.0
    UMI = 100 * (0.5*0.5 + 0.3*0.8 + 0.2*1.0) = 100 * 0.69 = 69.0
    """
    umi = urban_mobility_index(congestion_ratio=2.0, risk_score=0.2, weather_pen=0.0)
    assert umi == pytest.approx(69.0)


def test_umi_perfect_conditions() -> None:
    """Free flow, zero risk, benign weather -> UMI 100."""
    assert urban_mobility_index(1.0, 0.0, 0.0) == pytest.approx(100.0)


def test_umi_is_bounded() -> None:
    """UMI stays within [0, 100] for extreme inputs."""
    worst = urban_mobility_index(100.0, 1.0, 1.0)
    assert 0.0 <= worst <= 100.0


def test_umi_custom_weights() -> None:
    """Custom weights are honoured."""
    weights = MobilityWeights(congestion=1.0, risk=0.0, weather=0.0)
    # Only congestion matters: ratio 4 -> component 0.25 -> 25.0
    assert urban_mobility_index(4.0, 0.9, 0.9, weights) == pytest.approx(25.0)


def test_bpr_free_flow_and_capacity() -> None:
    """BPR is 1.0 at zero volume and 1.15 at exactly capacity (alpha=0.15)."""
    assert bpr_congestion_ratio(0.0, 6000.0) == pytest.approx(1.0)
    assert bpr_congestion_ratio(6000.0, 6000.0) == pytest.approx(1.15)


def test_bpr_monotonic_increasing() -> None:
    """Congestion ratio increases with volume."""
    low = bpr_congestion_ratio(3000.0, 6000.0)
    high = bpr_congestion_ratio(9000.0, 6000.0)
    assert high > low > 1.0


def test_weather_penalty_bounds() -> None:
    """Weather penalty is 0 in calm conditions and saturates at 1 in extremes."""
    assert weather_penalty(0.0, 0.0) == pytest.approx(0.0)
    assert weather_penalty(50.0, 100.0) == pytest.approx(1.0)


def test_mobility_agent_matches_formula() -> None:
    """MobilityAgent.compute_umi delegates to the pure formula."""
    agent = MobilityAgent()
    assert agent.compute_umi(2.0, 0.2, 0.0) == pytest.approx(69.0)
