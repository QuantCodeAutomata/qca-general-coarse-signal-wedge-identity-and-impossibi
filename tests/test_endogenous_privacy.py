"""
Tests for Exp 6: Endogenous Privacy Choice and Differential-Privacy Benefit Tradeoff.
"""

import numpy as np
import pytest

from src.endogenous_privacy import (
    dp_constant,
    deadweight_coefficient,
    privacy_benefit,
    welfare_objective,
    optimal_sigma_epsilon,
    optimal_sigma_epsilon_primitives,
    verify_foc,
    sigma_star_elasticities,
    delta_elasticity,
    theta_ratio,
    lambda_elasticity_amplification,
    beta_elasticity_amplification,
    check_high_privacy_regime,
    check_interiority,
    welfare_grid,
)


BASE = {"b": 0.5, "Delta_DP": 1.0, "delta": 0.01, "kappa": 0.1, "sigma_v": 1.0, "sigma_u": 1.0}


def make_params():
    b = BASE["b"]
    c = dp_constant(BASE["Delta_DP"], BASE["delta"])
    A = deadweight_coefficient(BASE["kappa"], BASE["sigma_v"], BASE["sigma_u"])
    return b, c, A


# -------------------------------------------------------------------------
# dp_constant tests
# -------------------------------------------------------------------------


def test_dp_constant_positive():
    """DP constant c = Delta_DP * sqrt(2 * ln(1.25 / delta)) should be positive."""
    c = dp_constant(1.0, 0.01)
    assert c > 0


def test_dp_constant_formula():
    """Verify exact formula: c = Delta_DP * sqrt(2 * ln(1.25 / delta))."""
    Delta_DP, delta = 1.0, 0.05
    expected = Delta_DP * np.sqrt(2 * np.log(1.25 / delta))
    assert abs(dp_constant(Delta_DP, delta) - expected) < 1e-12


def test_dp_constant_increases_with_delta_dp():
    """c should be linear in Delta_DP."""
    c1 = dp_constant(1.0, 0.01)
    c2 = dp_constant(2.0, 0.01)
    assert abs(c2 - 2 * c1) < 1e-12


# -------------------------------------------------------------------------
# Deadweight coefficient tests
# -------------------------------------------------------------------------


def test_deadweight_coefficient_positive():
    """A must be positive."""
    A = deadweight_coefficient(0.1, 1.0, 1.0)
    assert A > 0


def test_deadweight_coefficient_formula():
    """A = sqrt(2*pi)*kappa*sigma_v^2 / (64*sigma_u^3)."""
    kappa, sv, su = 0.2, 2.0, 1.5
    expected = np.sqrt(2 * np.pi) * kappa * sv**2 / (64 * su**3)
    assert abs(deadweight_coefficient(kappa, sv, su) - expected) < 1e-12


# -------------------------------------------------------------------------
# Privacy benefit tests
# -------------------------------------------------------------------------


def test_privacy_benefit_negative():
    """Privacy benefit -bc/sigma_epsilon < 0."""
    b, c, _ = make_params()
    for se in [0.1, 0.5, 1.0]:
        B = privacy_benefit(se, b, c)
        assert B < 0


def test_privacy_benefit_increases_with_sigma_epsilon():
    """Benefit becomes less negative as sigma_epsilon increases (less privacy)."""
    b, c, _ = make_params()
    B_vals = [privacy_benefit(se, b, c) for se in [0.1, 0.5, 1.0, 2.0]]
    for i in range(len(B_vals) - 1):
        assert B_vals[i] < B_vals[i + 1]  # more negative -> higher se = worse privacy


# -------------------------------------------------------------------------
# Welfare objective tests
# -------------------------------------------------------------------------


def test_welfare_objective_interior_maximum():
    """sigma_epsilon* should maximize welfare."""
    b, c, A = make_params()
    se_star = optimal_sigma_epsilon(b, c, A)
    W_star = welfare_objective(se_star, b, c, A)
    W_lo = welfare_objective(0.5 * se_star, b, c, A)
    W_hi = welfare_objective(2.0 * se_star, b, c, A)
    assert W_star > W_lo
    assert W_star > W_hi


# -------------------------------------------------------------------------
# Optimal sigma_epsilon tests
# -------------------------------------------------------------------------


def test_optimal_sigma_epsilon_positive():
    """sigma_epsilon* must be positive."""
    b, c, A = make_params()
    se_star = optimal_sigma_epsilon(b, c, A)
    assert se_star > 0


def test_optimal_sigma_epsilon_formula():
    """sigma_epsilon* = (bc/(4A))^(1/5)."""
    b, c, A = make_params()
    se_star = optimal_sigma_epsilon(b, c, A)
    expected = (b * c / (4 * A)) ** (1 / 5)
    assert abs(se_star - expected) < 1e-12


def test_optimal_sigma_epsilon_foc():
    """FOC bc/sigma^2 = 4A*sigma^3 should hold at optimum."""
    b, c, A = make_params()
    se_star = optimal_sigma_epsilon(b, c, A)
    assert verify_foc(se_star, b, c, A), "FOC not satisfied at optimum"


def test_primitives_formula_matches():
    """Primitives formula should match (bc/(4A))^(1/5)."""
    se_star1 = optimal_sigma_epsilon(*make_params())
    se_star2 = optimal_sigma_epsilon_primitives(
        BASE["b"], BASE["Delta_DP"], BASE["delta"],
        BASE["kappa"], BASE["sigma_v"], BASE["sigma_u"]
    )
    assert abs(se_star1 - se_star2) < 1e-12


# -------------------------------------------------------------------------
# Elasticity tests
# -------------------------------------------------------------------------


def test_sigma_star_elasticities_values():
    """Verify exact elasticities against paper values."""
    b, c, A = make_params()
    e = sigma_star_elasticities(b, c, A)
    assert abs(e["e_b"] - 1 / 5) < 1e-12
    assert abs(e["e_kappa"] - (-1 / 5)) < 1e-12
    assert abs(e["e_sigma_u"] - 3 / 5) < 1e-12
    assert abs(e["e_sigma_v"] - (-2 / 5)) < 1e-12
    assert abs(e["e_Delta_DP"] - 1 / 5) < 1e-12


def test_delta_elasticity_formula():
    """e_delta = -1 / (10 * ln(5/(4*delta)))."""
    for delta in [0.01, 0.05, 0.1]:
        e = delta_elasticity(delta)
        expected = -1.0 / (10.0 * np.log(1.25 / delta))
        assert abs(e - expected) < 1e-12, f"delta elasticity mismatch at delta={delta}"


# -------------------------------------------------------------------------
# Theta and amplification tests
# -------------------------------------------------------------------------


def test_theta_ratio_formula():
    """theta = (sigma_epsilon_star / sigma_u)^2."""
    b, c, A = make_params()
    se_star = optimal_sigma_epsilon(b, c, A)
    su = BASE["sigma_u"]
    theta = theta_ratio(se_star, su)
    expected = (se_star / su) ** 2
    assert abs(theta - expected) < 1e-12


def test_lambda_elasticity_range():
    """Lambda elasticity should lie in (1, 7/5) for theta in (0, inf)."""
    for theta in [1e-4, 0.01, 0.1, 1.0, 10.0, 100.0]:
        el = lambda_elasticity_amplification(theta)
        assert 1.0 < el < 7.0 / 5.0, f"Lambda elasticity out of range at theta={theta}: {el}"


def test_lambda_elasticity_limits():
    """As theta->0, elasticity->1; as theta->inf, elasticity->7/5."""
    assert abs(lambda_elasticity_amplification(1e-10) - 1.0) < 1e-6
    assert abs(lambda_elasticity_amplification(1e10) - 7 / 5) < 1e-5


def test_beta_elasticity_negative():
    """Beta elasticity should be negative (opposite sign to lambda)."""
    for theta in [0.01, 0.1, 1.0, 10.0]:
        el = beta_elasticity_amplification(theta)
        lam_el = lambda_elasticity_amplification(theta)
        assert abs(el + lam_el) < 1e-12, f"beta + lambda elasticity != 0 at theta={theta}"


# -------------------------------------------------------------------------
# Welfare grid tests
# -------------------------------------------------------------------------


def test_welfare_grid_returns_correct_shape():
    """welfare_grid should return array same length as se_grid."""
    b, c, A = make_params()
    se_grid = np.logspace(-2, 1, 50)
    W = welfare_grid(se_grid, b, c, A)
    assert len(W) == 50


def test_welfare_grid_maximum_near_analytical():
    """Numerical argmax of welfare grid should be close to analytical optimum."""
    b, c, A = make_params()
    se_star = optimal_sigma_epsilon(b, c, A)
    se_grid = np.logspace(-3, 2, 500)
    W = welfare_grid(se_grid, b, c, A)
    se_numerical = se_grid[np.argmax(W)]
    rel_err = abs(se_numerical - se_star) / se_star
    assert rel_err < 0.05, f"Numerical optimum {se_numerical} too far from analytical {se_star}"


# -------------------------------------------------------------------------
# Regime checks
# -------------------------------------------------------------------------


def test_check_high_privacy_regime_type():
    """high_privacy_holds should return a bool-valued dict."""
    b, c, A = make_params()
    se_star = optimal_sigma_epsilon(b, c, A)
    result = check_high_privacy_regime(se_star, c)
    assert isinstance(result["high_privacy_holds"], bool)


def test_check_interiority_type():
    """Interiority check should return a dict with boolean flag."""
    result = check_interiority(
        BASE["b"], dp_constant(BASE["Delta_DP"], BASE["delta"]),
        BASE["kappa"], BASE["sigma_u"], BASE["sigma_v"]
    )
    assert isinstance(result["interior_condition_holds"], bool)
