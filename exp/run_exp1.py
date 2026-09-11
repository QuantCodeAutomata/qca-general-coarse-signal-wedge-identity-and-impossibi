"""
Experiment 1: General Coarse-Signal Wedge Identity and Impossibility Result.

Validates the wedge identity Pi_M = E[(Q-v)y] = -Cov(v-Q,y) - E[v-Q]E[y]
and the impossibility theorem via Monte Carlo simulation.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from src.wedge_identities import (
    compute_pnl,
    wedge_general,
    wedge_single_price,
    strict_coarsening_metric,
    verify_identities,
    simulate_gaussian_example,
    build_verification_table,
)


def run_exp1() -> None:
    """Run Experiment 1: Coarse-Signal Wedge Identity Validation."""
    print("=" * 70)
    print("Experiment 1: Coarse-Signal Wedge Identity and Impossibility Result")
    print("=" * 70)

    cases: list[dict] = []

    # ------------------------------------------------------------------ #
    # Case A: Standard coarsening (sigma_epsilon = 0.5)                   #
    # ------------------------------------------------------------------ #
    print("\n[Case A] Strict coarsening: sigma_epsilon = 0.5")
    v, y, S, Q, Ev_given_S, Ey_given_S = simulate_gaussian_example(
        n_samples=500_000, rng_seed=42,
        sigma_v=1.0, sigma_u=0.5, sigma_epsilon=0.5,
    )
    result_A = verify_identities(
        v, y, Q, Ev_given_S=Ev_given_S, Ey_given_S=Ey_given_S, atol=5e-4
    )
    result_A["case_id"] = "A_strict_coarsening"
    cases.append(result_A)

    print(f"  Direct P&L E[(Q-v)y]          : {result_A['direct_pnl']:.6f}")
    print(f"  Wedge general decomposition    : {result_A['wedge_general']:.6f}")
    print(f"  Wedge single-price formula     : {result_A['wedge_single_price']:.6f}")
    print(f"  Strict coarsening Var(y-E[y|S]): {result_A['strict_coarsening_variance']:.6f}")
    print(f"  |Abs error general|            : {result_A['abs_error_general']:.2e}")
    print(f"  |Abs error single-price|       : {result_A['abs_error_single']:.2e}")
    print(f"  PASS general identity          : {result_A['pass_general']}")
    print(f"  PASS single-price identity     : {result_A['pass_single']}")
    print(f"  Subsidy negative (pi_M <= 0)   : {result_A['direct_pnl'] <= 0}")

    # ------------------------------------------------------------------ #
    # Case B: No coarsening (sigma_epsilon -> 0)                          #
    # ------------------------------------------------------------------ #
    print("\n[Case B] No coarsening: sigma_epsilon -> 0")
    v_nc, y_nc, S_nc, Q_nc, Ev_nc, Ey_nc = simulate_gaussian_example(
        n_samples=500_000, rng_seed=123,
        sigma_v=1.0, sigma_u=0.5, sigma_epsilon=1e-12,
    )
    result_B = verify_identities(
        v_nc, y_nc, Q_nc, Ev_given_S=Ev_nc, Ey_given_S=Ey_nc, atol=5e-4
    )
    result_B["case_id"] = "B_no_coarsening"
    cases.append(result_B)

    scm_B = result_B["strict_coarsening_variance"]
    print(f"  Strict coarsening Var(y-E[y|S]): {scm_B:.2e}  (should be ~0)")
    print(f"  Direct P&L pi_M                : {result_B['direct_pnl']:.6f}  (should be ~0)")
    print(f"  PASS general identity          : {result_B['pass_general']}")
    print(f"  Zero subsidy condition         : {abs(result_B['direct_pnl']) < 5e-4}")

    # ------------------------------------------------------------------ #
    # Case C: Strong coarsening (sigma_epsilon = 2.0)                     #
    # ------------------------------------------------------------------ #
    print("\n[Case C] Strong coarsening: sigma_epsilon = 2.0")
    v_sc, y_sc, S_sc, Q_sc, Ev_sc, Ey_sc = simulate_gaussian_example(
        n_samples=500_000, rng_seed=7,
        sigma_v=1.0, sigma_u=0.5, sigma_epsilon=2.0,
    )
    result_C = verify_identities(
        v_sc, y_sc, Q_sc, Ev_given_S=Ev_sc, Ey_given_S=Ey_sc, atol=5e-4
    )
    result_C["case_id"] = "C_strong_coarsening"
    cases.append(result_C)

    print(f"  Strict coarsening Var(y-E[y|S]): {result_C['strict_coarsening_variance']:.6f}")
    print(f"  Direct P&L pi_M                : {result_C['direct_pnl']:.6f}  (should be < 0)")
    print(f"  PASS general identity          : {result_C['pass_general']}")
    print(f"  PASS single-price identity     : {result_C['pass_single']}")
    print(f"  Strictly negative pi_M         : {result_C['direct_pnl'] < 0}")

    # ------------------------------------------------------------------ #
    # Summary table                                                        #
    # ------------------------------------------------------------------ #
    print("\n--- Summary Verification Table ---")
    df = build_verification_table(cases)
    cols = [
        "case_id", "direct_pnl", "wedge_general", "wedge_single_price",
        "strict_coarsening_variance", "abs_error_general", "pass_general", "pass_single",
    ]
    print(df[cols].to_string(index=False))

    # Save results
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/exp1_wedge_identity.csv", index=False)
    print("\nResults saved to results/exp1_wedge_identity.csv")

    # Verify all identities pass
    n_pass = df["pass_general"].sum()
    print(f"\nOverall: {n_pass}/{len(df)} cases passed the general identity check.")
    assert n_pass == len(df), f"Some general identity checks failed!"


if __name__ == "__main__":
    run_exp1()
