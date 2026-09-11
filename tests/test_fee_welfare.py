"""
Tests for Exp 5: Fee-Based Break-Even Recovery and Deadweight Loss under Privacy.
"""

import numpy as np
import pytest

from src.fee_welfare import (
    no_fee_volume,
    liquidity_trader_volume,
    break_even_fee,
    break_even_fee_formula,
    deadweight_loss,
    deadweight_at_breakeven,
    small_noise_tau_expansion,
    small_noise_dwl_expansion,
    log_log_slope_check,
    fee_calibration_table,
    cara_kappa,
    cara_deadweight,
)
from src.kyle_model import kyle_subsidy


# -------------------------------------------------------------------------
# Volume tests
# -------------------------------------------------------------------------


def test_no_fee_volume_positive():
    """No-fee volume should be positive."""
    for su, se in [(1, 0), (1, 0.5), (1, 1), (2, 1)]:
        vol = no_fee_volume(su, se)
        assert vol > 0, f"Expected positive volume at su={su},se={se}"


def test_no_fee_volume_formula():
    """Q(0) = sqrt(2/pi) * (sigma_u + sqrt(sigma_u^2 + sigma_epsilon^2))."""
    su, se = 1.0, 1.0
    expected = np.sqrt(2 / np.pi) * (su + np.sqrt(su**2 + se**2))
    assert abs(no_fee_volume(su, se) - expected) < 1e-12


def test_liquidity_trader_volume_formula():
    """U(0) = sqrt(2/pi) * sigma_u."""
    for su in [0.5, 1.0, 2.0]:
        expected = np.sqrt(2 / np.pi) * su
        assert abs(liquidity_trader_volume(su) - expected) < 1e-12


# -------------------------------------------------------------------------
# Break-even fee tests
# -------------------------------------------------------------------------


def test_break_even_fee_zero_at_zero_epsilon():
    """Break-even fee should be zero when sigma_epsilon = 0."""
    assert abs(break_even_fee(1.0, 1.0, 0.0)) < 1e-12
    assert abs(break_even_fee_formula(1.0, 1.0, 0.0)) < 1e-12


def test_break_even_fee_positive():
    """Break-even fee should be positive for sigma_epsilon > 0."""
    for se in [0.1, 0.5, 1.0, 2.0]:
        tau = break_even_fee(1.0, 1.0, se)
        assert tau > 0, f"Expected positive fee at se={se}"


def test_break_even_fee_recovers_subsidy():
    """tau* * Q(0) should equal |pi_M|."""
    sv, su = 1.0, 1.0
    for se in [0.1, 0.5, 1.0, float(np.sqrt(2)), 2.0]:
        tau = break_even_fee(sv, su, se)
        Q0 = no_fee_volume(su, se)
        sub = kyle_subsidy(sv, su, se)
        assert abs(tau * Q0 - sub) < 1e-12, \
            f"tau*Q0 != subsidy at se={se}: {tau*Q0} vs {sub}"


def test_break_even_fee_formulas_agree():
    """Both formula implementations should give the same result."""
    sv, su = 1.0, 1.0
    for se in [0.1, 0.5, 1.0, 2.0]:
        tau1 = break_even_fee(sv, su, se)
        tau2 = break_even_fee_formula(sv, su, se)
        assert abs(tau1 - tau2) < 1e-12, f"Fee formulas disagree at se={se}"


# -------------------------------------------------------------------------
# Deadweight loss tests
# -------------------------------------------------------------------------


def test_dwl_zero_at_zero_tau():
    """Deadweight loss = 0 when tau = 0."""
    assert abs(deadweight_loss(0.0, 1.0, 1.0)) < 1e-12


def test_dwl_positive():
    """Deadweight loss should be positive for tau > 0."""
    for tau in [0.01, 0.1, 0.5]:
        dwl = deadweight_loss(tau, 1.0, 1.0)
        assert dwl >= 0, f"Expected non-negative DWL at tau={tau}"


def test_deadweight_at_breakeven_zero_at_zero_epsilon():
    """DWL should be zero when sigma_epsilon = 0."""
    assert abs(deadweight_at_breakeven(1.0, 1.0, 0.0, 1.0)) < 1e-12


def test_deadweight_at_breakeven_positive():
    """DWL at tau* should be positive for sigma_epsilon > 0."""
    for se in [0.1, 0.5, 1.0]:
        dwl = deadweight_at_breakeven(1.0, 1.0, se, 1.0)
        assert dwl > 0, f"Expected positive DWL at se={se}"


def test_deadweight_smaller_than_subsidy():
    """DWL should be smaller than gross subsidy (it's fourth-order vs second-order)."""
    sv, su, kappa = 1.0, 1.0, 1.0
    for se in [0.01, 0.05, 0.1, 0.2]:
        dwl = deadweight_at_breakeven(sv, su, se, kappa)
        sub = kyle_subsidy(sv, su, se)
        assert dwl < sub, f"DWL={dwl} should be less than subsidy={sub} for small se={se}"


# -------------------------------------------------------------------------
# Asymptotic tests
# -------------------------------------------------------------------------


def test_small_noise_tau_close_to_exact():
    """Small-noise tau approximation should be close for small se."""
    sv, su = 1.0, 1.0
    for se in [0.001, 0.01, 0.05]:
        tau_exact = break_even_fee(sv, su, se)
        tau_approx = small_noise_tau_expansion(sv, su, se)
        rel_err = abs(tau_exact - tau_approx) / tau_exact
        assert rel_err < 0.1, f"Small-noise tau approx inaccurate at se={se}: {rel_err}"


def test_small_noise_dwl_close_to_exact():
    """Small-noise DWL approximation should be close for small se."""
    sv, su, kappa = 1.0, 1.0, 1.0
    for se in [0.001, 0.01, 0.05]:
        dwl_exact = deadweight_at_breakeven(sv, su, se, kappa)
        dwl_approx = small_noise_dwl_expansion(sv, su, se, kappa)
        rel_err = abs(dwl_exact - dwl_approx) / (dwl_exact + 1e-20)
        assert rel_err < 0.2, f"Small-noise DWL approx inaccurate at se={se}: {rel_err}"


# -------------------------------------------------------------------------
# Log-log slope tests
# -------------------------------------------------------------------------


def test_log_log_slopes():
    """Subsidy ~ se^2, tau* ~ se^2, DWL ~ se^4 (slope check)."""
    slopes = log_log_slope_check(1.0, 1.0, 1.0, n_points=30)
    assert abs(slopes["slope_subsidy"] - 2.0) < 0.1, f"Subsidy slope: {slopes['slope_subsidy']}"
    assert abs(slopes["slope_tau"] - 2.0) < 0.1, f"tau slope: {slopes['slope_tau']}"
    assert abs(slopes["slope_dwl"] - 4.0) < 0.2, f"DWL slope: {slopes['slope_dwl']}"


# -------------------------------------------------------------------------
# CARA robustness tests
# -------------------------------------------------------------------------


def test_cara_kappa_positive():
    """CARA kappa should be positive."""
    kappa = cara_kappa(0.001, 1.0, 1.0)
    assert kappa > 0


def test_cara_dwl_matches_reduced_form():
    """CARA leading-order DWL should agree with reduced-form at small sigma_epsilon.

    cara_deadweight uses pi*se^4/(64*gamma*su^4), which is the leading-order
    expansion of deadweight_at_breakeven(kappa_cara).  They agree only when
    sigma_epsilon << sigma_u; here we use se=0.01 (1 % of su) so the relative
    error is at most O((se/su)^2) ~ 1e-4.
    """
    sv, su, gamma, se = 1.0, 1.0, 0.001, 0.01  # small-noise regime
    kappa_c = cara_kappa(gamma, su, sv)
    dwl_cara = cara_deadweight(sv, su, se, gamma)
    dwl_rf = deadweight_at_breakeven(sv, su, se, kappa_c)
    # Accept up to 1 % relative error (leading-order approximation)
    assert abs(dwl_cara - dwl_rf) / max(abs(dwl_rf), 1e-30) < 0.01, \
        f"CARA vs reduced-form mismatch: {dwl_cara} vs {dwl_rf}"


# -------------------------------------------------------------------------
# Calibration table
# -------------------------------------------------------------------------


def test_fee_calibration_table_shape():
    """Calibration table should have one row per ratio."""
    ratios = [0.1, 0.5, 1.0]
    table = fee_calibration_table(1.0, 1.0, ratios, kappa=1.0)
    assert len(table) == len(ratios)


def test_fee_calibration_bps_positive():
    """Break-even fee in bps should be positive for se > 0."""
    table = fee_calibration_table(1.0, 1.0, [0.1, 0.5, 1.0], kappa=1.0)
    for _, row in table.iterrows():
        assert row["tau_star_bps"] >= 0
