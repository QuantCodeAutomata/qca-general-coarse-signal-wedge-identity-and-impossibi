"""
Tests for Exp 2: Single-Period Kyle Model with Additive Gaussian Privacy Noise.
"""

import numpy as np
import pytest

from src.kyle_model import (
    kyle_equilibrium,
    kyle_pnls,
    kyle_subsidy,
    kyle_first_derivative,
    kyle_second_derivative,
    kyle_inflection_point,
    kyle_small_noise_asymptotic,
    kyle_large_noise_asymptotic,
    kyle_projection_coefficients,
    kyle_residual_covariance,
    kyle_dimensionless_table,
    kyle_btc_calibration,
)


# -------------------------------------------------------------------------
# Equilibrium invariants
# -------------------------------------------------------------------------


def test_kyle_lambda_beta_product():
    """lambda_0 * beta_0 = 1/2 for all valid parameters."""
    for sv, su, se in [(1, 1, 0), (1, 1, 1), (2, 1, 0.5), (1, 2, float(np.sqrt(2)))]:
        eq = kyle_equilibrium(sv, su, se)
        assert abs(eq["lambda_beta_product"] - 0.5) < 1e-12, \
            f"lambda*beta != 0.5 for sv={sv},su={su},se={se}"


def test_kyle_zero_sum():
    """pi_I + pi_N + pi_M = 0 for all valid parameters."""
    configs = [(1, 1, 0), (1, 1, 1), (3000, 1000, 500), (1, 1, float(np.sqrt(2)))]
    for sv, su, se in configs:
        pnls = kyle_pnls(sv, su, se)
        # 1e-9 accommodates floating-point rounding at large parameter scale
        assert abs(pnls["zero_sum_check"]) < 1e-9, \
            f"Zero-sum failed for sv={sv},su={su},se={se}: {pnls['zero_sum_check']}"


def test_kyle_subsidy_zero_at_zero_epsilon():
    """Subsidy should be exactly zero when sigma_epsilon = 0."""
    assert kyle_subsidy(1.0, 1.0, 0.0) == 0.0


def test_kyle_subsidy_positive():
    """Subsidy magnitude should be strictly positive for sigma_epsilon > 0."""
    for se in [0.001, 0.1, 1.0, 5.0]:
        sub = kyle_subsidy(1.0, 1.0, se)
        assert sub > 0, f"Expected positive subsidy for se={se}"


def test_kyle_subsidy_monotone():
    """Subsidy should be strictly increasing in sigma_epsilon."""
    sv, su = 1.0, 1.0
    se_vals = [0.1, 0.5, 1.0, 2.0, 3.0]
    subs = [kyle_subsidy(sv, su, se) for se in se_vals]
    for i in range(len(subs) - 1):
        assert subs[i] < subs[i + 1], f"Subsidy not monotone at se={se_vals[i]}"


def test_kyle_subsidy_formula_verification():
    """Verify |pi_M| = lambda_0 * sigma_epsilon^2."""
    for sv, su, se in [(1, 1, 0.5), (1, 1, 1), (2, 1, 0.5)]:
        eq = kyle_equilibrium(sv, su, se)
        sub = kyle_subsidy(sv, su, se)
        sub_from_lambda = eq["lambda_0"] * se**2
        assert abs(sub - sub_from_lambda) < 1e-12, \
            f"|pi_M| != lambda * se^2 at sv={sv},su={su},se={se}"


# -------------------------------------------------------------------------
# Derivatives and inflection point
# -------------------------------------------------------------------------


def test_first_derivative_positive():
    """First derivative should be strictly positive for sigma_epsilon > 0."""
    for se in [0.01, 0.5, 1.0, float(np.sqrt(2)), 2.0]:
        d1 = kyle_first_derivative(1.0, 1.0, se)
        assert d1 > 0, f"Expected positive first derivative at se={se}"


def test_first_derivative_numerical():
    """Verify first derivative numerically via finite differences."""
    sv, su = 1.0, 1.0
    eps = 1e-7
    for se in [0.1, 0.5, 1.0, 2.0]:
        fd = (kyle_subsidy(sv, su, se + eps) - kyle_subsidy(sv, su, se - eps)) / (2 * eps)
        analytic = kyle_first_derivative(sv, su, se)
        assert abs(fd - analytic) < 1e-6, f"FD mismatch at se={se}: fd={fd}, analytic={analytic}"


def test_second_derivative_sign_flip():
    """Second derivative should be positive before inflection and negative after."""
    sv, su = 1.0, 1.0
    infl = kyle_inflection_point(su)
    d2_before = kyle_second_derivative(sv, su, 0.5 * infl)
    d2_after = kyle_second_derivative(sv, su, 2.0 * infl)
    assert d2_before > 0, "Second derivative should be positive before inflection"
    assert d2_after < 0, "Second derivative should be negative after inflection"


def test_inflection_point():
    """Inflection at sigma_epsilon = sqrt(2) * sigma_u."""
    for su in [0.5, 1.0, 2.0]:
        infl = kyle_inflection_point(su)
        assert abs(infl - np.sqrt(2) * su) < 1e-12


# -------------------------------------------------------------------------
# Asymptotics
# -------------------------------------------------------------------------


def test_small_noise_asymptotic_accuracy():
    """Small-noise approximation should be close to exact for small sigma_epsilon."""
    sv, su = 1.0, 1.0
    for se in [0.001, 0.01, 0.05]:
        exact = kyle_subsidy(sv, su, se)
        approx = kyle_small_noise_asymptotic(sv, su, se)
        rel_err = abs(exact - approx) / exact
        assert rel_err < 0.1, f"Small-noise approx too inaccurate at se={se}: rel_err={rel_err}"


def test_large_noise_asymptotic_accuracy():
    """Large-noise approximation should be close to exact for large sigma_epsilon."""
    sv, su = 1.0, 1.0
    for se in [10.0, 50.0, 100.0]:
        exact = kyle_subsidy(sv, su, se)
        approx = kyle_large_noise_asymptotic(sv, se)
        rel_err = abs(exact - approx) / exact
        assert rel_err < 0.05, f"Large-noise approx too inaccurate at se={se}: rel_err={rel_err}"


# -------------------------------------------------------------------------
# Projection and residual covariance
# -------------------------------------------------------------------------


def test_projection_coeff_ev_equals_lambda():
    """coeff_Ev_given_ytilde should equal lambda_0."""
    for sv, su, se in [(1, 1, 0.5), (2, 1, 1), (1, 2, 1)]:
        proj = kyle_projection_coefficients(sv, su, se)
        eq = kyle_equilibrium(sv, su, se)
        assert abs(proj["coeff_Ev_given_ytilde"] - eq["lambda_0"]) < 1e-12


def test_residual_covariance_equals_pi_M():
    """-Cov(r_v, r_y) should equal pi_M analytically."""
    for sv, su, se in [(1, 1, 0.5), (2, 1, 1), (1, 1, float(np.sqrt(2)))]:
        pnls = kyle_pnls(sv, su, se)
        rc = kyle_residual_covariance(sv, su, se)
        assert abs(rc - pnls["pi_M"]) < 1e-12, \
            f"Residual covariance != pi_M at sv={sv},su={su},se={se}"


# -------------------------------------------------------------------------
# Dimensionless table
# -------------------------------------------------------------------------


def test_dimensionless_table_paper_targets():
    """Dimensionless table should match paper's appendix values to 3dp."""
    table = kyle_dimensionless_table()
    paper_targets = [
        (0.000, 0.500, 1.000, 0.000),
        (0.500, 0.447, 1.118, 0.112),
        (1.000, 0.354, 1.414, 0.354),
        (float(np.sqrt(2)), 0.289, 1.732, 0.577),
        (2.000, 0.224, 2.236, 0.894),
        (3.000, 0.158, 3.162, 1.423),
        (5.000, 0.098, 5.099, 2.451),
    ]
    tol = 0.001
    for i, (se, lam, bet, sub) in enumerate(paper_targets):
        row = table.iloc[i]
        assert abs(row["lambda"] - lam) <= tol, \
            f"lambda mismatch at se={se}: {row['lambda']} vs {lam}"
        assert abs(row["beta"] - bet) <= tol, \
            f"beta mismatch at se={se}: {row['beta']} vs {bet}"
        assert abs(row["subsidy"] - sub) <= tol, \
            f"subsidy mismatch at se={se}: {row['subsidy']} vs {sub}"


# -------------------------------------------------------------------------
# BTC calibration
# -------------------------------------------------------------------------


def test_btc_calibration_order_of_magnitude():
    """BTC subsidy values should be in the millions USD range for given ratios."""
    table = kyle_btc_calibration()
    expected_order = [15e3, 335e3, 1.06e6, 1.73e6, 2.68e6]
    tolerance = 2.0  # factor of 2 allowed for order check
    for i, exp_val in enumerate(expected_order):
        val = table.iloc[i]["subsidy_usd_per_day"]
        assert val > exp_val / tolerance and val < exp_val * tolerance, \
            f"BTC subsidy out of expected range at ratio={table.iloc[i]['sigma_epsilon_ratio']}: {val} vs ~{exp_val}"


# -------------------------------------------------------------------------
# Input validation
# -------------------------------------------------------------------------


def test_negative_sigma_v_raises():
    with pytest.raises(AssertionError):
        kyle_equilibrium(-1.0, 1.0, 0.5)


def test_negative_sigma_epsilon_raises():
    with pytest.raises(AssertionError):
        kyle_equilibrium(1.0, 1.0, -0.1)
