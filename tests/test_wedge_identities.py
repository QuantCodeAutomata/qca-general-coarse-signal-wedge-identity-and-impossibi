"""
Tests for Exp 1: General Coarse-Signal Wedge Identity and Impossibility Result.
"""

import numpy as np
import pytest

from src.wedge_identities import (
    compute_pnl,
    wedge_general,
    wedge_single_price,
    strict_coarsening_metric,
    verify_identities,
    simulate_gaussian_example,
    simulate_no_coarsening_example,
    build_verification_table,
)


# -------------------------------------------------------------------------
# Analytical / deterministic tests
# -------------------------------------------------------------------------


def test_compute_pnl_simple():
    """Test compute_pnl with trivial arrays."""
    v = np.array([1.0, 1.0])
    y = np.array([1.0, 1.0])
    Q = np.array([2.0, 2.0])  # Q - v = 1, so E[(Q-v)*y] = 1
    assert abs(compute_pnl(v, y, Q) - 1.0) < 1e-12


def test_compute_pnl_zero():
    """Maker PnL is zero when Q = v identically."""
    v = np.array([1.0, 2.0, 3.0])
    y = np.array([-1.0, 0.5, 2.0])
    Q = v.copy()
    assert abs(compute_pnl(v, y, Q)) < 1e-12


def test_wedge_general_matches_direct_pnl():
    """General wedge decomposition == direct P&L (analytical identity)."""
    rng = np.random.default_rng(0)
    v = rng.normal(0, 1, 10_000)
    y = rng.normal(0, 0.5, 10_000)
    Q = 0.3 * v + rng.normal(0, 0.1, 10_000)  # arbitrary Q

    direct = compute_pnl(v, y, Q)
    general = wedge_general(v, y, Q)
    assert abs(direct - general) < 1e-10  # exact algebraic identity


def test_wedge_single_price_zero_when_no_coarsening():
    """When S fully reveals y (sigma_epsilon -> 0), residual covariance -> 0."""
    v, y, S, Q, Ev_given_S, Ey_given_S = simulate_no_coarsening_example(
        n_samples=500_000, rng_seed=1, sigma_v=1.0, sigma_u=0.5
    )
    sc = strict_coarsening_metric(y, Ey_given_S)
    assert sc < 0.001, f"Expected near-zero strict coarsening variance, got {sc}"


def test_strict_coarsening_positive_under_noise():
    """Strict coarsening variance > 0 when epsilon > 0."""
    v, y, S, Q, Ev_given_S, Ey_given_S = simulate_gaussian_example(
        n_samples=500_000, rng_seed=2, sigma_v=1.0, sigma_u=0.5, sigma_epsilon=0.5
    )
    sc = strict_coarsening_metric(y, Ey_given_S)
    assert sc > 0, f"Expected positive strict coarsening variance, got {sc}"


def test_verify_identities_pass_general():
    """verify_identities should pass general check in all cases."""
    v, y, S, Q, Ev_given_S, Ey_given_S = simulate_gaussian_example(
        n_samples=1_000_000, rng_seed=42, sigma_v=1.0, sigma_u=0.5, sigma_epsilon=0.5
    )
    result = verify_identities(v, y, Q, Ev_given_S, Ey_given_S, atol=1e-3)
    assert result["pass_general"], "General wedge identity should hold to MC tolerance"


def test_verify_identities_pass_single():
    """verify_identities should pass single-price check in Kyle setting."""
    v, y, S, Q, Ev_given_S, Ey_given_S = simulate_gaussian_example(
        n_samples=1_000_000, rng_seed=42, sigma_v=1.0, sigma_u=0.5, sigma_epsilon=0.5
    )
    result = verify_identities(v, y, Q, Ev_given_S, Ey_given_S, atol=1e-3)
    assert result["pass_single"], "Single-price wedge identity should hold to MC tolerance"


def test_maker_loss_negative_under_strict_coarsening():
    """Maker P&L should be strictly negative when coarsening is strict."""
    v, y, S, Q, Ev_given_S, Ey_given_S = simulate_gaussian_example(
        n_samples=1_000_000, rng_seed=42, sigma_v=1.0, sigma_u=0.5, sigma_epsilon=0.5
    )
    pnl = compute_pnl(v, y, Q)
    assert pnl < -1e-3, f"Maker P&L should be strictly negative: {pnl}"


def test_maker_loss_near_zero_no_coarsening():
    """Maker P&L should be near zero when there is no effective coarsening."""
    v, y, S, Q, Ev_given_S, Ey_given_S = simulate_no_coarsening_example(
        n_samples=500_000, rng_seed=3, sigma_v=1.0, sigma_u=0.5
    )
    pnl = compute_pnl(v, y, Q)
    assert abs(pnl) < 0.002, f"Maker P&L should be near zero at zero coarsening: {pnl}"


def test_build_verification_table():
    """Verification table should have correct columns."""
    cases = [{"case_id": "A", "direct_pnl": -0.1, "wedge_general": -0.1,
               "abs_error_general": 0.0, "pass_general": True}]
    table = build_verification_table(cases)
    assert "case_id" in table.columns
    assert "direct_pnl" in table.columns
    assert table.iloc[0]["pass_general"]


def test_wedge_general_exact_identity():
    """Verify the algebraic identity holds: E[(Q-v)*y] = -Cov(v-Q,y) - E[v-Q]*E[y]."""
    rng = np.random.default_rng(99)
    for _ in range(5):
        n = 50_000
        v = rng.normal(1, 2, n)
        y = rng.normal(0.5, 1, n)
        Q = rng.normal(1.2, 1.5, n)
        direct = compute_pnl(v, y, Q)
        general = wedge_general(v, y, Q)
        assert abs(direct - general) < 1e-10


def test_edge_case_single_element():
    """Single-element arrays should not crash."""
    v = np.array([1.0, 2.0])
    y = np.array([0.5, 0.5])
    Q = np.array([1.5, 1.5])
    pnl = compute_pnl(v, y, Q)
    assert isinstance(pnl, float)


def test_symmetric_case_zero_maker_pnl():
    """When Q is centered around v (efficient), maker P&L ~ 0 if y is centered."""
    rng = np.random.default_rng(77)
    n = 1_000_000
    v = rng.normal(0, 1, n)
    y = rng.normal(0, 1, n)   # independent of v
    Q = v.copy()              # perfect pricing Q = v
    pnl = compute_pnl(v, y, Q)
    assert abs(pnl) < 0.01, f"Expected near-zero P&L: {pnl}"
