"""
Experiment 4: Continuous-Time Kyle-Back Model with Brownian Privacy Noise.

Verifies constant lambda, time-varying beta and Sigma, cumulative P&Ls,
instantaneous wedge rate, and the factor-of-two relation vs single-period.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from src.kyle_back_ct import (
    ct_kyle_lambda,
    ct_kyle_beta,
    ct_kyle_sigma,
    ct_kyle_equilibrium,
    ct_kyle_pnls,
    ct_kyle_wedge_rate,
    ct_kyle_horizon_scaling,
    ct_vs_single_period_ratio,
    ct_kyle_simulate,
    ct_sigma_path,
    ct_time_varying_privacy,
)


def run_exp4() -> None:
    """Run Experiment 4: Continuous-Time Kyle-Back Model."""
    print("=" * 70)
    print("Experiment 4: Continuous-Time Kyle-Back Model with Brownian Privacy Noise")
    print("=" * 70)

    os.makedirs("results", exist_ok=True)

    test_configs = [
        {"sigma_v": 1.0, "sigma_u": 1.0, "sigma_epsilon": 0.0},
        {"sigma_v": 1.0, "sigma_u": 1.0, "sigma_epsilon": 1.0},
        {"sigma_v": 1.0, "sigma_u": 1.0, "sigma_epsilon": float(np.sqrt(2))},
        {"sigma_v": 2.0, "sigma_u": 1.0, "sigma_epsilon": 0.5},
    ]

    # ------------------------------------------------------------------ #
    # 1. Equilibrium objects                                               #
    # ------------------------------------------------------------------ #
    print("\n[1] Equilibrium lambda, Sigma(0), Sigma(1):")
    rows = []
    for cfg in test_configs:
        sv, su, se = cfg["sigma_v"], cfg["sigma_u"], cfg["sigma_epsilon"]
        eq = ct_kyle_equilibrium(sv, su, se)
        lam = eq["lambda"]
        Sig0 = eq["Sigma_0"]
        Sig1 = eq["Sigma_1"]
        rows.append({
            "sigma_v": sv, "sigma_u": su, "sigma_epsilon": se,
            "lambda": lam,
            "lambda_expected": sv / np.sqrt(su**2 + se**2) if (su**2+se**2) > 0 else sv/su,
            "Sigma_0": Sig0,
            "Sigma_0_expected": sv**2,
            "Sigma_1": Sig1,
        })
        print(f"  {cfg}: lambda={lam:.4f}, Sigma(0)={Sig0:.4f}, Sigma(1)={Sig1:.4f}")

    # Verify boundary conditions
    for r in rows:
        assert abs(r["Sigma_0"] - r["Sigma_0_expected"]) < 1e-12, "Sigma(0) != sigma_v^2!"
        assert abs(r["Sigma_1"]) < 1e-12, "Sigma(1) != 0!"
        assert abs(r["lambda"] - r["lambda_expected"]) < 1e-12, "lambda mismatch!"
    print("  All boundary conditions verified: Sigma(0)=sigma_v^2, Sigma(1)=0.")

    # ------------------------------------------------------------------ #
    # 2. beta(t) path                                                      #
    # ------------------------------------------------------------------ #
    print("\n[2] beta(t) path (sigma_v=sigma_u=sigma_epsilon=1):")
    t_vals = [0.0, 0.25, 0.5, 0.75, 0.9]
    sv, su, se = 1.0, 1.0, 1.0
    sc = np.sqrt(su**2 + se**2)
    for t in t_vals:
        beta_computed = ct_kyle_beta(t, sv, su, se)
        beta_expected = sc / (sv * (1.0 - t))
        print(f"  t={t:.2f}: beta={beta_computed:.4f}, expected={beta_expected:.4f}, match={abs(beta_computed-beta_expected)<1e-12}")

    # ------------------------------------------------------------------ #
    # 3. Cumulative P&Ls and zero-sum                                      #
    # ------------------------------------------------------------------ #
    print("\n[3] Cumulative P&Ls and zero-sum check:")
    pnl_rows = []
    for cfg in test_configs:
        sv, su, se = cfg["sigma_v"], cfg["sigma_u"], cfg["sigma_epsilon"]
        pnls = ct_kyle_pnls(sv, su, se)
        zero_sum = pnls["zero_sum_check"]
        pnl_rows.append({**cfg, **pnls, "zero_sum_ok": abs(zero_sum) < 1e-12})
        print(f"  {cfg}: Pi_I={pnls['Pi_I']:.4f}, Pi_N={pnls['Pi_N']:.4f}, "
              f"Pi_M={pnls['Pi_M']:.4f}, zero_sum={zero_sum:.2e}")
    assert all(r["zero_sum_ok"] for r in pnl_rows), "Zero-sum accounting failed!"
    print("  All zero-sum checks passed.")

    # ------------------------------------------------------------------ #
    # 4. Instantaneous wedge rate                                          #
    # ------------------------------------------------------------------ #
    print("\n[4] Instantaneous wedge rate and cumulative subsidy:")
    for cfg in test_configs:
        sv, su, se = cfg["sigma_v"], cfg["sigma_u"], cfg["sigma_epsilon"]
        rate = ct_kyle_wedge_rate(sv, su, se)
        cumulative_subsidy_from_rate = abs(rate)  # integrated over [0,1]
        pnls = ct_kyle_pnls(sv, su, se)
        print(f"  se={se:.3f}: wedge_rate={rate:.4f}, |Pi_M|_from_rate={cumulative_subsidy_from_rate:.4f}, "
              f"|Pi_M|_exact={abs(pnls['Pi_M']):.4f}, match={abs(cumulative_subsidy_from_rate - abs(pnls['Pi_M']))<1e-12}")

    # ------------------------------------------------------------------ #
    # 5. Factor-of-two relation                                            #
    # ------------------------------------------------------------------ #
    print("\n[5] CT vs single-period subsidy ratio (should = 2.0):")
    for cfg in test_configs:
        sv, su, se = cfg["sigma_v"], cfg["sigma_u"], cfg["sigma_epsilon"]
        ratio = ct_vs_single_period_ratio(sv, su, se)
        print(f"  se={se:.3f}: ratio={ratio:.6f} (should be 2.0)", end="")
        if se == 0.0:
            print("  [no-privacy: ratio undefined, NaN expected]")
        else:
            assert abs(ratio - 2.0) < 1e-12, f"Factor-of-two violated! ratio={ratio}"
            print("  OK")

    # ------------------------------------------------------------------ #
    # 6. Generic horizon scaling                                           #
    # ------------------------------------------------------------------ #
    print("\n[6] Horizon scaling |Pi_M(T)| = sqrt(T) * sigma_v * se^2 / sc:")
    sv, su, se = 1.0, 1.0, 1.0
    for T in [0.25, 0.5, 1.0, 2.0, 4.0]:
        sub_T = ct_kyle_horizon_scaling(T, sv, su, se)
        sub_1 = ct_kyle_horizon_scaling(1.0, sv, su, se)
        ratio = sub_T / sub_1
        print(f"  T={T:.2f}: |Pi_M(T)|={sub_T:.4f}, ratio to T=1: {ratio:.4f} (expected={np.sqrt(T):.4f})")

    # ------------------------------------------------------------------ #
    # 7. Time-varying privacy intensity                                    #
    # ------------------------------------------------------------------ #
    print("\n[7] Time-varying privacy: avg_se^2 matches constant formula at avg:")
    avg_se2 = 1.0  # constant sigma_epsilon=1 case
    sv, su = 1.0, 1.0
    sub_tv = ct_time_varying_privacy(avg_se2, sv, su)
    pnls_ct = ct_kyle_pnls(sv, su, 1.0)
    print(f"  TV subsidy={sub_tv:.6f}, CT formula={abs(pnls_ct['Pi_M']):.6f}, match={abs(sub_tv-abs(pnls_ct['Pi_M']))<1e-12}")

    # ------------------------------------------------------------------ #
    # 8. Optional simulation validation (sigma_v=sigma_u=sigma_epsilon=1)  #
    # ------------------------------------------------------------------ #
    print("\n[8] Monte Carlo path simulation (n_paths=3000, n_steps=500):")
    sim = ct_kyle_simulate(
        sigma_v=1.0, sigma_u=1.0, sigma_epsilon=1.0,
        n_steps=500, n_paths=3000, seed=42,
    )
    print(f"  Analytical Pi_M: {sim['analytical_Pi_M']:.6f}")
    print(f"  Sample Pi_M    : {sim['sample_Pi_M']:.6f}")
    print(f"  Abs error      : {sim['abs_error_Pi_M']:.4f}")
    print(f"  Zero-sum       : {sim['zero_sum_sample']:.4f}")

    # Save equilibrium path
    t_grid = np.linspace(0.0, 0.99, 100)
    Sigma_path = ct_sigma_path(t_grid, sigma_v=1.0)
    path_df = pd.DataFrame({
        "t": t_grid,
        "Sigma": Sigma_path,
        "beta": ct_kyle_beta(t_grid, 1.0, 1.0, 1.0),
    })
    path_df.to_csv("results/exp4_sigma_path.csv", index=False)
    print("\nResults saved to results/exp4_sigma_path.csv")

    # Summary table
    summary = []
    for cfg in test_configs:
        sv, su, se = cfg["sigma_v"], cfg["sigma_u"], cfg["sigma_epsilon"]
        pnls = ct_kyle_pnls(sv, su, se)
        lam = ct_kyle_lambda(sv, su, se)
        summary.append({**cfg, "lambda": lam, **pnls})
    pd.DataFrame(summary).to_csv("results/exp4_summary.csv", index=False)
    print("Results saved to results/exp4_summary.csv")


if __name__ == "__main__":
    run_exp4()
