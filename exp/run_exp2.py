"""
Experiment 2: Single-Period Kyle Model with Additive Gaussian Privacy Noise.

Reproduces equilibrium coefficients, P&Ls, subsidy, comparative statics,
asymptotic orders, dimensionless table, and BTC/USDT calibration.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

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
    kyle_simulate,
)


def run_exp2() -> None:
    """Run Experiment 2: Single-Period Kyle Model."""
    print("=" * 70)
    print("Experiment 2: Single-Period Kyle Model with Gaussian Privacy Noise")
    print("=" * 70)

    os.makedirs("results", exist_ok=True)

    # ------------------------------------------------------------------ #
    # 1. Equilibrium at test cases                                         #
    # ------------------------------------------------------------------ #
    test_params = [
        (1.0, 1.0, 0.0),
        (1.0, 1.0, 1.0),
        (1.0, 1.0, float(np.sqrt(2))),
        (2.0, 1.0, 1.0),
        (1.0, 2.0, 1.0),
    ]

    print("\n[1] Equilibrium and P&L verification:")
    rows = []
    for sv, su, se in test_params:
        eq = kyle_equilibrium(sv, su, se)
        pnls = kyle_pnls(sv, su, se)
        sub = kyle_subsidy(sv, su, se)
        rc = kyle_residual_covariance(sv, su, se)
        rows.append({
            "sigma_v": sv, "sigma_u": su, "sigma_epsilon": se,
            "lambda_0": eq["lambda_0"],
            "beta_0": eq["beta_0"],
            "lambda_beta": eq["lambda_beta_product"],
            "pi_I": pnls["pi_I"],
            "pi_N": pnls["pi_N"],
            "pi_M": pnls["pi_M"],
            "zero_sum": pnls["zero_sum_check"],
            "subsidy": sub,
            "residual_cov": rc,
            "subsidy_eq_residual_cov": abs(sub - abs(rc)) < 1e-12,
        })

    df_eq = pd.DataFrame(rows)
    print(df_eq[["sigma_v","sigma_u","sigma_epsilon","lambda_0","beta_0","lambda_beta","zero_sum","subsidy"]].to_string(index=False))

    # Verify lambda * beta = 0.5 in all cases
    all_half = all(abs(r["lambda_beta"] - 0.5) < 1e-12 for r in rows)
    print(f"\nlambda_0 * beta_0 = 0.5 for all cases: {all_half}")
    assert all_half, "lambda * beta != 0.5!"

    all_zero_sum = all(abs(r["zero_sum"]) < 1e-12 for r in rows)
    print(f"Zero-sum accounting holds for all cases: {all_zero_sum}")
    assert all_zero_sum, "Zero-sum accounting failed!"

    all_rc_match = all(r["subsidy_eq_residual_cov"] for r in rows)
    print(f"Residual covariance equals subsidy for all cases: {all_rc_match}")

    # ------------------------------------------------------------------ #
    # 2. Dimensionless table (sigma_v = sigma_u = 1)                      #
    # ------------------------------------------------------------------ #
    print("\n[2] Appendix Dimensionless Table (sigma_v = sigma_u = 1):")
    dim_table = kyle_dimensionless_table()
    print(dim_table.to_string(index=False))

    # Paper targets
    paper_targets = [
        (0.000, 0.500, 1.000, 0.000),
        (0.500, 0.447, 1.118, 0.112),
        (1.000, 0.354, 1.414, 0.354),
        (float(np.sqrt(2)), 0.289, 1.732, 0.577),
        (2.000, 0.224, 2.236, 0.894),
        (3.000, 0.158, 3.162, 1.423),
        (5.000, 0.098, 5.099, 2.451),
    ]
    print("\nComparison to paper targets (tolerance 0.001):")
    for i, (se_t, lam_t, bet_t, sub_t) in enumerate(paper_targets):
        row = dim_table.iloc[i]
        ok = (
            abs(row["lambda"] - lam_t) <= 0.001
            and abs(row["beta"] - bet_t) <= 0.001
            and abs(row["subsidy"] - sub_t) <= 0.001
        )
        print(f"  sigma_eps={se_t:.3f}: lambda={row['lambda']:.3f} ({lam_t}), "
              f"beta={row['beta']:.3f} ({bet_t}), "
              f"subsidy={row['subsidy']:.3f} ({sub_t}), PASS={ok}")

    # ------------------------------------------------------------------ #
    # 3. Derivatives and inflection point                                  #
    # ------------------------------------------------------------------ #
    print("\n[3] Derivatives and inflection point (sigma_v=sigma_u=1):")
    sv, su = 1.0, 1.0
    infl = kyle_inflection_point(su)
    print(f"  Inflection at sigma_epsilon = sqrt(2) * sigma_u = {infl:.4f}")

    se_vals = [0.5, 1.0, infl, 2.0, 3.0]
    for se in se_vals:
        d1 = kyle_first_derivative(sv, su, se)
        d2 = kyle_second_derivative(sv, su, se)
        print(f"  se={se:.3f}: d|pi_M|/dse={d1:.4f} (>0?{d1>0}), "
              f"d^2|pi_M|/dse^2={d2:.4f} (sign={'+'if d2>0 else '-'})")

    d2_below = kyle_second_derivative(sv, su, 0.5 * infl)
    d2_above = kyle_second_derivative(sv, su, 1.5 * infl)
    print(f"  d^2|pi_M|/dse^2 below inflection > 0: {d2_below > 0}")
    print(f"  d^2|pi_M|/dse^2 above inflection < 0: {d2_above < 0}")
    assert d2_below > 0 and d2_above < 0, "Inflection point check failed!"

    # ------------------------------------------------------------------ #
    # 4. Asymptotic checks                                                 #
    # ------------------------------------------------------------------ #
    print("\n[4] Asymptotic checks (sigma_v=sigma_u=1):")
    for se in [0.01, 0.05, 0.1]:
        exact = kyle_subsidy(sv, su, se)
        small = kyle_small_noise_asymptotic(sv, su, se)
        rel_err = abs(exact - small) / exact if exact > 0 else float("nan")
        print(f"  small noise se={se}: exact={exact:.6f}, approx={small:.6f}, rel_err={rel_err:.4f}")

    for se in [5.0, 10.0, 20.0]:
        exact = kyle_subsidy(sv, su, se)
        large = kyle_large_noise_asymptotic(sv, se)
        rel_err = abs(exact - large) / exact
        print(f"  large noise se={se}: exact={exact:.4f}, approx={large:.4f}, rel_err={rel_err:.4f}")

    # ------------------------------------------------------------------ #
    # 5. Monte Carlo validation                                            #
    # ------------------------------------------------------------------ #
    print("\n[5] Monte Carlo simulation validation (sigma_v=sigma_u=sigma_epsilon=1, n=500k):")
    sim = kyle_simulate(sigma_v=1.0, sigma_u=1.0, sigma_epsilon=1.0, n_samples=500_000, seed=42)
    print(f"  Analytical pi_M: {sim['analytical_pi_M']:.6f}")
    print(f"  Sample pi_M    : {sim['sample_pi_M']:.6f}")
    print(f"  Abs error      : {sim['abs_error_pi_M']:.6f}")
    print(f"  Std error      : {sim['std_error_pi_M']:.6f}")
    print(f"  Zero-sum check : {sim['zero_sum_sample']:.6f}")

    # ------------------------------------------------------------------ #
    # 6. BTC/USDT calibration                                             #
    # ------------------------------------------------------------------ #
    print("\n[6] BTC/USDT Calibration:")
    btc_table = kyle_btc_calibration()
    print(btc_table[["sigma_epsilon_ratio","subsidy_usd_per_day","subsidy_normalized"]].to_string(index=False))

    expected_subs = [15_000, 335_000, 1_060_000, 1_730_000, 2_680_000]
    print("\nComparison to paper targets (order of magnitude):")
    for i, exp_sub in enumerate(expected_subs):
        row = btc_table.iloc[i]
        ratio = row["subsidy_usd_per_day"] / exp_sub
        print(f"  ratio={row['sigma_epsilon_ratio']:.3f}: computed={row['subsidy_usd_per_day']:.0f}, "
              f"target={exp_sub}, ratio={ratio:.2f}")

    # Save results
    dim_table.to_csv("results/exp2_dimensionless_table.csv", index=False)
    btc_table.to_csv("results/exp2_btc_calibration.csv", index=False)
    print("\nResults saved to results/exp2_dimensionless_table.csv")
    print("Results saved to results/exp2_btc_calibration.csv")


if __name__ == "__main__":
    run_exp2()
