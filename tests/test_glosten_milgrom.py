"""
Tests for Exp 3: Glosten-Milgrom Model with Binary Direction-Flipping Privacy Channel.
"""

import numpy as np
import pytest

from src.glosten_milgrom import (
    gm_quotes,
    gm_exact_pnls,
    gm_weighted_zero_sum_check,
    gm_executed_price_wedge,
    gm_single_price_residual,
    enumerate_gm_outcomes,
    gm_parameter_sweep,
    gm_dp_interpretation,
)


V_H, V_L, MU = 1.5, 0.5, 0.5
DELTA = V_H - V_L


# -------------------------------------------------------------------------
# Quote tests
# -------------------------------------------------------------------------


def test_quotes_symmetric_around_midpoint():
    """Ask and bid should be symmetric around (v_H + v_L) / 2."""
    midpoint = (V_H + V_L) / 2.0
    for eta in [0.0, 0.1, 0.25, 0.5]:
        ask, bid, spread = gm_quotes(V_H, V_L, MU, eta)
        assert abs(ask - midpoint - (midpoint - bid)) < 1e-12, \
            f"Quotes not symmetric at eta={eta}"


def test_quotes_spread_formula():
    """Spread = mu * (1 - 2*eta) * Delta."""
    for eta in [0.0, 0.1, 0.25, 0.5]:
        _, _, spread = gm_quotes(V_H, V_L, MU, eta)
        expected = MU * (1 - 2 * eta) * DELTA
        assert abs(spread - expected) < 1e-12, f"Spread formula failed at eta={eta}"


def test_spread_zero_at_half():
    """Spread collapses to zero when eta = 0.5."""
    _, _, spread = gm_quotes(V_H, V_L, MU, 0.5)
    assert abs(spread) < 1e-12


def test_spread_max_at_zero():
    """Spread is mu * Delta when eta = 0."""
    _, _, spread = gm_quotes(V_H, V_L, MU, 0.0)
    assert abs(spread - MU * DELTA) < 1e-12


def test_spread_decreasing_in_eta():
    """Spread should decrease as eta increases from 0 to 0.5."""
    etas = np.linspace(0, 0.5, 10)
    spreads = [gm_quotes(V_H, V_L, MU, e)[2] for e in etas]
    for i in range(len(spreads) - 1):
        assert spreads[i] >= spreads[i + 1] - 1e-12


# -------------------------------------------------------------------------
# P&L tests
# -------------------------------------------------------------------------


def test_pnl_zero_subsidy_at_eta_zero():
    """Maker should have zero P&L (zero subsidy) when eta = 0."""
    pnls = gm_exact_pnls(V_H, V_L, MU, 0.0)
    assert abs(pnls["pi_M"]) < 1e-12


def test_pnl_max_subsidy_at_eta_half():
    """Maker subsidy should be mu * Delta / 2 at eta = 0.5."""
    pnls = gm_exact_pnls(V_H, V_L, MU, 0.5)
    expected_subsidy = MU * DELTA / 2.0
    assert abs(abs(pnls["pi_M"]) - expected_subsidy) < 1e-12


def test_subsidy_formula():
    """Maker loss = mu * eta * Delta for all eta."""
    for eta in [0.0, 0.1, 0.25, 0.3, 0.5]:
        pnls = gm_exact_pnls(V_H, V_L, MU, eta)
        expected = -MU * eta * DELTA
        assert abs(pnls["pi_M"] - expected) < 1e-12, f"Subsidy formula failed at eta={eta}"


def test_subsidy_monotone_in_eta():
    """Subsidy magnitude should increase with eta."""
    etas = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
    subs = [abs(gm_exact_pnls(V_H, V_L, MU, e)["pi_M"]) for e in etas]
    for i in range(len(subs) - 1):
        assert subs[i] <= subs[i + 1] + 1e-12


# -------------------------------------------------------------------------
# Zero-sum tests
# -------------------------------------------------------------------------


def test_weighted_zero_sum_all_eta():
    """Weighted zero-sum mu*pi_I + (1-mu)*pi_N + pi_M = 0 for all eta in [0,0.5]."""
    for eta in [0.0, 0.1, 0.25, 0.5]:
        assert gm_weighted_zero_sum_check(V_H, V_L, MU, eta), \
            f"Weighted zero-sum failed at eta={eta}"


# -------------------------------------------------------------------------
# Wedge tests
# -------------------------------------------------------------------------


def test_executed_price_wedge_equals_pi_M():
    """Executed-price wedge should match pi_M."""
    for eta in [0.0, 0.1, 0.25, 0.5]:
        pnls = gm_exact_pnls(V_H, V_L, MU, eta)
        wedge = gm_executed_price_wedge(V_H, V_L, MU, eta)
        assert abs(wedge - pnls["pi_M"]) < 1e-12, \
            f"Executed-price wedge != pi_M at eta={eta}: {wedge} vs {pnls['pi_M']}"


def test_single_price_residual_differs_from_pi_M():
    """Single-price residual covariance should NOT equal pi_M in GM model (eta > 0).

    Note: eta=0.5 is excluded because at maximal channel degradation the two
    expressions coincide by symmetry (-2μη(1-η)Δ = -μηΔ when η=1/2), which
    is a mathematical coincidence, not a counter-example.
    """
    for eta in [0.1, 0.25]:
        pnls = gm_exact_pnls(V_H, V_L, MU, eta)
        sp = gm_single_price_residual(V_H, V_L, MU, eta)
        assert abs(sp - pnls["pi_M"]) > 1e-8, \
            f"Single-price residual mistakenly equals pi_M at eta={eta}"


# -------------------------------------------------------------------------
# State enumeration tests
# -------------------------------------------------------------------------


def test_enumeration_probabilities_sum_to_one():
    """All outcome probabilities must sum to 1."""
    for eta in [0.0, 0.1, 0.25, 0.5]:
        outcomes = enumerate_gm_outcomes(V_H, V_L, MU, eta)
        total = outcomes["prob"].sum()
        assert abs(total - 1.0) < 1e-12, f"Probabilities don't sum to 1 at eta={eta}: {total}"


def test_enumeration_pi_M_matches_formula():
    """Enumerated maker P&L must match the exact formula."""
    for eta in [0.0, 0.1, 0.25, 0.5]:
        outcomes = enumerate_gm_outcomes(V_H, V_L, MU, eta)
        E_maker = (outcomes["maker_pnl"] * outcomes["prob"]).sum()
        pnls = gm_exact_pnls(V_H, V_L, MU, eta)
        assert abs(E_maker - pnls["pi_M"]) < 1e-12, \
            f"Enumerated pi_M={E_maker} doesn't match formula={pnls['pi_M']} at eta={eta}"


# -------------------------------------------------------------------------
# Parameter sweep
# -------------------------------------------------------------------------


def test_sweep_shape():
    """Sweep should cover [0, 0.5] with positive number of rows."""
    sweep = gm_parameter_sweep(V_H, V_L, MU)
    assert len(sweep) > 10
    assert sweep["eta"].min() >= 0.0
    assert sweep["eta"].max() <= 0.5 + 1e-12


def test_dp_interpretation_monotone():
    """Subsidy should be monotone decreasing in epsilon_DP."""
    dp = gm_dp_interpretation(V_H, V_L, MU)
    subs = dp["subsidy"].values
    eps_dp = dp["epsilon_DP"].values
    # Higher epsilon_DP means less privacy noise -> less subsidy
    for i in range(len(eps_dp) - 1):
        if eps_dp[i] < eps_dp[i + 1]:
            assert subs[i] >= subs[i + 1] - 1e-12


# -------------------------------------------------------------------------
# Input validation
# -------------------------------------------------------------------------


def test_eta_out_of_range_raises():
    with pytest.raises((AssertionError, ValueError)):
        gm_quotes(1.5, 0.5, 0.5, -0.1)


def test_negative_mu_raises():
    with pytest.raises((AssertionError, ValueError)):
        gm_quotes(1.5, 0.5, -0.1, 0.2)


def test_delta_positive():
    """v_H must be strictly greater than v_L."""
    with pytest.raises((AssertionError, ValueError)):
        gm_quotes(0.5, 1.5, 0.5, 0.2)
