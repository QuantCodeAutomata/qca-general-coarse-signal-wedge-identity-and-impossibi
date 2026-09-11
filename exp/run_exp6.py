"""
Experiment 6: Endogenous Privacy Choice, Differential-Privacy Benefit Tradeoff,
and Elasticity Amplification.

Validates closed-form interior optimum, comparative-static elasticities,
corner/interiority checks, and lambda/beta amplification.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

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


# Canonical illustrative parameters
BASE_PARAMS = {
    "b": 0.5,
    "Delta_DP": 1.0,
    "delta": 0.01,
    "kappa": 0.1,
    "sigma_v": 1.0,
    "sigma_u": 1.0,
}


def run_exp6() -> None:
    """Run Experiment 6: Endogenous Privacy Choice."""
    print("=" * 70)
    print("Experiment 6: Endogenous Privacy Choice and DP Benefit Tradeoff")
    print("=" * 70)

    os.makedirs("results", exist_ok=True)

    b = BASE_PARAMS["b"]
    DDP = BASE_PARAMS["Delta_DP"]
    delta = BASE_PARAMS["delta"]
    kappa = BASE_PARAMS["kappa"]
    sv = BASE_PARAMS["sigma_v"]
    su = BASE_PARAMS["sigma_u"]

    c = dp_constant(DDP, delta)
    A = deadweight_coefficient(kappa, sv, su)
    sigma_star = optimal_sigma_epsilon(b, c, A)

    print(f"\nBase parameters: {BASE_PARAMS}")
    print(f"  c = Delta_DP * sqrt(2*ln(1.25/delta)) = {c:.6f}")
    print(f"  A = sqrt(2*pi)*kappa*sigma_v^2/(64*sigma_u^3) = {A:.6f}")
    print(f"  sigma_epsilon* = (bc/(4A))^(1/5) = {sigma_star:.6f}")

    # ------------------------------------------------------------------ #
    # 1. Interior optimum and FOC verification                             #
    # ------------------------------------------------------------------ #
    print("\n[1] Interior optimum and FOC verification:")
    foc_ok = verify_foc(sigma_star, b, c, A)
    print(f"  FOC bc/sigma^2 = 4A*sigma^3: {foc_ok}")
    assert foc_ok, "FOC not satisfied at computed optimum!"

    # Verify via primitives formula
    sigma_star_prim = optimal_sigma_epsilon_primitives(b, DDP, delta, kappa, sv, su)
    print(f"  Primitives formula gives sigma_epsilon* = {sigma_star_prim:.6f}")
    assert abs(sigma_star - sigma_star_prim) < 1e-12, "Primitives formula disagrees!"

    # Welfare at optimum vs nearby points
    W_star = welfare_objective(sigma_star, b, c, A)
    W_lo = welfare_objective(0.9 * sigma_star, b, c, A)
    W_hi = welfare_objective(1.1 * sigma_star, b, c, A)
    print(f"  W(sigma*-10%) = {W_lo:.6f}, W(sigma*) = {W_star:.6f}, W(sigma*+10%) = {W_hi:.6f}")
    print(f"  Interior maximum confirmed: {W_star > W_lo and W_star > W_hi}")
    assert W_star > W_lo and W_star > W_hi, "Welfare optimum is not at interior!"

    # ------------------------------------------------------------------ #
    # 2. Comparative-static elasticities                                   #
    # ------------------------------------------------------------------ #
    print("\n[2] Comparative-static elasticities (d ln sigma*/ d ln param):")
    e = sigma_star_elasticities(b, c, A)
    expected = {"e_b": 1/5, "e_kappa": -1/5, "e_sigma_u": 3/5, "e_sigma_v": -2/5, "e_Delta_DP": 1/5}

    print(f"  {'Parameter':<15} {'Analytical':>12} {'Expected':>12} {'OK?':>6}")
    for key, expected_val in expected.items():
        computed = e[key]
        ok = abs(computed - expected_val) < 1e-12
        print(f"  {key:<15} {computed:>12.4f} {expected_val:>12.4f} {ok!s:>6}")
        assert ok, f"Elasticity mismatch for {key}!"

    e_delta = delta_elasticity(delta)
    e_delta_expected = -1.0 / (10.0 * np.log(1.25 / delta))
    print(f"  {'e_delta':<15} {e_delta:>12.6f} {e_delta_expected:>12.6f} {abs(e_delta-e_delta_expected)<1e-12!s:>6}")
    assert abs(e_delta - e_delta_expected) < 1e-12

    # Numerical verification via finite differences
    print("\n  Numerical verification via finite differences (1% perturbation):")
    eps_rel = 0.01
    fd_checks = [
        ("b", b, lambda b2: optimal_sigma_epsilon(b2, c, A)),
        ("kappa", kappa, lambda k2: optimal_sigma_epsilon(b, c, deadweight_coefficient(k2, sv, su))),
        ("sigma_u", su, lambda su2: optimal_sigma_epsilon(b, c, deadweight_coefficient(kappa, sv, su2))),
        ("sigma_v", sv, lambda sv2: optimal_sigma_epsilon(b, c, deadweight_coefficient(kappa, sv2, su))),
    ]
    expected_els = {"b": 1/5, "kappa": -1/5, "sigma_u": 3/5, "sigma_v": -2/5}
    for param_name, param_val, fn in fd_checks:
        sigma_hi = fn(param_val * (1 + eps_rel))
        sigma_lo = fn(param_val * (1 - eps_rel))
        fd_elasticity = (np.log(sigma_hi) - np.log(sigma_lo)) / (2 * np.log(1 + eps_rel))
        expected_el = expected_els[param_name]
        print(f"  {param_name}: FD elasticity={fd_elasticity:.4f}, expected={expected_el:.4f}, "
              f"match={abs(fd_elasticity - expected_el) < 0.01}")

    # ------------------------------------------------------------------ #
    # 3. Theta and elasticity amplification                                #
    # ------------------------------------------------------------------ #
    print("\n[3] Theta and price-impact elasticity amplification:")
    theta_star = theta_ratio(sigma_star, su)
    lambda_el = lambda_elasticity_amplification(theta_star)
    beta_el = beta_elasticity_amplification(theta_star)
    print(f"  theta = (sigma*/sigma_u)^2 = {theta_star:.6f}")
    print(f"  d ln lambda* / d ln sigma_v = {lambda_el:.6f}")
    print(f"  d ln beta* / d ln sigma_v   = {beta_el:.6f}")
    print(f"  Range check: lambda elasticity in (1, 7/5) = ({lambda_el > 1}, {lambda_el < 7/5})")
    assert 1.0 < lambda_el < 7.0 / 5.0, f"Lambda elasticity out of range: {lambda_el}"

    # Verify at limits
    e_theta0 = lambda_elasticity_amplification(0.0)
    e_thetainf = lambda_elasticity_amplification(1e9)
    print(f"  At theta->0: lambda_el = {e_theta0:.4f} (expected 1.0)")
    print(f"  At theta->inf: lambda_el = {e_thetainf:.4f} (expected {7/5:.4f})")
    assert abs(e_theta0 - 1.0) < 1e-10
    assert abs(e_thetainf - 7.0 / 5.0) < 1e-5

    # ------------------------------------------------------------------ #
    # 4. Interiority and high-privacy regime checks                        #
    # ------------------------------------------------------------------ #
    print("\n[4] Interiority and high-privacy regime checks:")
    int_check = check_interiority(b, c, kappa, su, sv)
    hp_check = check_high_privacy_regime(sigma_star, c)
    print(f"  Interiority condition holds: {int_check['interior_condition_holds']} "
          f"(LHS={int_check['lhs']:.4f}, RHS={int_check['rhs']:.4f})")
    print(f"  High-privacy holds (sigma* > c): {hp_check['high_privacy_holds']} "
          f"(sigma*={hp_check['sigma_epsilon_star']:.4f}, c={hp_check['c']:.4f})")

    # ------------------------------------------------------------------ #
    # 5. Sensitivity sweep over sigma_epsilon grid                         #
    # ------------------------------------------------------------------ #
    print("\n[5] Welfare objective on sigma_epsilon grid:")
    se_grid = np.logspace(-2, 1, 200)
    W_vals = welfare_grid(se_grid, b, c, A)
    idx_max = np.argmax(W_vals)
    sigma_numerical = se_grid[idx_max]
    print(f"  Numerical argmax: sigma_epsilon* ~ {sigma_numerical:.4f}")
    print(f"  Analytical sigma_epsilon*      : {sigma_star:.4f}")
    print(f"  Close match: {abs(sigma_numerical - sigma_star) / sigma_star < 0.02}")

    # Elasticity amplification sweep vs theta
    theta_vals = np.logspace(-2, 2, 50)
    lambda_els = np.array([lambda_elasticity_amplification(th) for th in theta_vals])
    ampl_df = pd.DataFrame({"theta": theta_vals, "lambda_elasticity": lambda_els})
    ampl_df.to_csv("results/exp6_amplification.csv", index=False)

    # Save welfare grid
    welfare_df = pd.DataFrame({"sigma_epsilon": se_grid, "W": W_vals})
    welfare_df.to_csv("results/exp6_welfare_grid.csv", index=False)

    print("\nResults saved to results/exp6_welfare_grid.csv")
    print("Results saved to results/exp6_amplification.csv")


if __name__ == "__main__":
    run_exp6()
