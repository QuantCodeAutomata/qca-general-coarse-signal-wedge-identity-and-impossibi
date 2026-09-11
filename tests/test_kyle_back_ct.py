"""
Tests for Exp 4: Continuous-Time Kyle-Back Model with Brownian Privacy Noise.
"""

import numpy as np
import pytest

from src.kyle_back_ct import (
    ct_kyle_lambda,
    ct_kyle_beta,
    ct_kyle_sigma,
    ct_kyle_equilibrium,
    ct_kyle_pnls,
    ct_kyle_wedge_rate,
    ct_kyle_horizon_scaling,
    ct_vs_single_period_ratio,
    ct_sigma_path,
    ct_time_varying_privacy,
)


# -------------------------------------------------------------------------
# Equilibrium object tests
# -------------------------------------------------------------------------


def test_lambda_constant_formula():
    """lambda(t) = sigma_v / sqrt(sigma_u^2 + sigma_epsilon^2)."""
    sv, su, se = 1.0, 1.0, 1.0
    expected = sv / np.sqrt(su**2 + se**2)
    lam = ct_kyle_lambda(sv, su, se)
    assert abs(lam - expected) < 1e-12


def test_beta_formula():
    """beta(t) = sqrt(sigma_u^2 + sigma_epsilon^2) / (sigma_v * (1-t))."""
    sv, su, se = 1.0, 1.0, 1.0
    sc = np.sqrt(su**2 + se**2)
    for t in [0.0, 0.25, 0.5, 0.75, 0.9]:
        expected = sc / (sv * (1.0 - t))
        beta_t = ct_kyle_beta(t, sv, su, se)
        assert abs(beta_t - expected) < 1e-12, f"beta mismatch at t={t}"


def test_sigma_path_linear():
    """Sigma(t) = sigma_v^2 * (1-t) should be linear."""
    sv = 2.0
    t_grid = np.linspace(0, 0.99, 100)
    Sigma_t = ct_kyle_sigma(t_grid, sv)
    expected = sv**2 * (1 - t_grid)
    np.testing.assert_allclose(Sigma_t, expected, atol=1e-12)


def test_sigma_boundary_conditions():
    """Sigma(0) = sigma_v^2, Sigma(1) = 0."""
    sv = 1.5
    assert abs(ct_kyle_sigma(0.0, sv) - sv**2) < 1e-12
    assert abs(ct_kyle_sigma(1.0, sv)) < 1e-12


def test_equilibrium_lambda():
    """ct_kyle_equilibrium returns correct lambda."""
    sv, su, se = 1.0, 1.0, 1.0
    eq = ct_kyle_equilibrium(sv, su, se)
    expected_lam = sv / np.sqrt(su**2 + se**2)
    assert abs(eq["lambda"] - expected_lam) < 1e-12


def test_equilibrium_sigma_boundary():
    """Equilibrium Sigma(0) = sigma_v^2, Sigma(1) = 0."""
    for sv, su, se in [(1, 1, 0), (2, 1, 1), (1, 1, float(np.sqrt(2)))]:
        eq = ct_kyle_equilibrium(sv, su, se)
        assert abs(eq["Sigma_0"] - sv**2) < 1e-12
        assert abs(eq["Sigma_1"]) < 1e-12


# -------------------------------------------------------------------------
# P&L tests
# -------------------------------------------------------------------------


def test_ct_zero_sum():
    """Pi_I + Pi_N + Pi_M = 0."""
    for sv, su, se in [(1, 1, 0), (1, 1, 1), (2, 1, 0.5)]:
        pnls = ct_kyle_pnls(sv, su, se)
        assert abs(pnls["zero_sum_check"]) < 1e-12, \
            f"CT zero-sum failed at sv={sv},su={su},se={se}: {pnls['zero_sum_check']}"


def test_ct_maker_zero_no_privacy():
    """Maker P&L = 0 when sigma_epsilon = 0."""
    pnls = ct_kyle_pnls(1.0, 1.0, 0.0)
    assert abs(pnls["Pi_M"]) < 1e-12


def test_ct_maker_negative_privacy():
    """Maker P&L < 0 when sigma_epsilon > 0."""
    for se in [0.1, 0.5, 1.0, 2.0]:
        pnls = ct_kyle_pnls(1.0, 1.0, se)
        assert pnls["Pi_M"] < 0, f"CT maker P&L should be negative at se={se}"


def test_ct_subsidy_formula():
    """Pi_M = -sigma_v * sigma_epsilon^2 / sqrt(sigma_u^2 + sigma_epsilon^2)."""
    sv, su, se = 1.0, 1.0, 1.0
    pnls = ct_kyle_pnls(sv, su, se)
    sc = np.sqrt(su**2 + se**2)
    expected = -(sv * se**2) / sc
    assert abs(pnls["Pi_M"] - expected) < 1e-12


# -------------------------------------------------------------------------
# Wedge rate tests
# -------------------------------------------------------------------------


def test_wedge_rate_integrates_to_subsidy():
    """Wedge rate * 1 (integrated) should equal |Pi_M|."""
    sv, su, se = 1.0, 1.0, 1.0
    rate = ct_kyle_wedge_rate(sv, su, se)
    pnls = ct_kyle_pnls(sv, su, se)
    # |rate| * T (T=1) = |Pi_M|
    assert abs(abs(rate) - abs(pnls["Pi_M"])) < 1e-12


def test_wedge_rate_formula():
    """Wedge rate = -lambda * sigma_epsilon^2."""
    sv, su, se = 2.0, 1.0, 0.5
    lam = ct_kyle_lambda(sv, su, se)
    rate = ct_kyle_wedge_rate(sv, su, se)
    expected = -lam * se**2
    assert abs(rate - expected) < 1e-12


# -------------------------------------------------------------------------
# Factor-of-two relation tests
# -------------------------------------------------------------------------


def test_factor_of_two_relation():
    """CT subsidy at T=1 = 2 * single-period subsidy for all se > 0."""
    for sv, su, se in [(1, 1, 0.5), (1, 1, 1), (2, 1, 0.5), (1, 1, float(np.sqrt(2)))]:
        ratio = ct_vs_single_period_ratio(sv, su, se)
        assert abs(ratio - 2.0) < 1e-12, \
            f"Factor-of-two violated at sv={sv},su={su},se={se}: ratio={ratio}"


def test_factor_of_two_handles_zero_epsilon():
    """For sigma_epsilon = 0, ratio is NaN or inf (zero/zero)."""
    ratio = ct_vs_single_period_ratio(1.0, 1.0, 0.0)
    # Both Pi_M_CT and pi_M_SP are 0; NaN or some non-negative value is fine
    assert np.isnan(ratio) or ratio == 0.0 or np.isinf(ratio)


# -------------------------------------------------------------------------
# Horizon scaling tests
# -------------------------------------------------------------------------


def test_horizon_scaling():
    """|Pi_M(T)| = sqrt(T) * sigma_v * se^2 / sc."""
    sv, su, se = 1.0, 1.0, 1.0
    sc = np.sqrt(su**2 + se**2)
    base = sv * se**2 / sc  # T=1 subsidy
    for T in [0.25, 0.5, 1.0, 2.0]:
        scaled = ct_kyle_horizon_scaling(T, sv, su, se)
        expected = np.sqrt(T) * base
        assert abs(scaled - expected) < 1e-12, f"Horizon scaling failed at T={T}"


# -------------------------------------------------------------------------
# Time-varying privacy
# -------------------------------------------------------------------------


def test_time_varying_matches_constant():
    """For constant se, time-varying formula = constant formula."""
    sv, su, se = 1.0, 1.0, 1.0
    avg_se2 = se**2
    tv = ct_time_varying_privacy(avg_se2, sv, su)
    pnls = ct_kyle_pnls(sv, su, se)
    assert abs(tv - abs(pnls["Pi_M"])) < 1e-12


# -------------------------------------------------------------------------
# Sigma path
# -------------------------------------------------------------------------


def test_sigma_path_returns_correct_shape():
    """Sigma path should return array of correct length."""
    t_grid = np.linspace(0, 0.99, 50)
    path = ct_sigma_path(t_grid, sigma_v=1.0)
    assert len(path) == 50
    assert path[0] > path[-1], "Sigma should decrease over time"
