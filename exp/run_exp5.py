"""
Experiment 5: Fee-Based Break-Even Recovery and Deadweight Loss under Privacy.

Validates break-even fee formula, no-fee volume, Harberger DWL expression,
and the order comparison: gross subsidy O(se^2), deadweight O(se^4).
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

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


def run_exp5() -> None:
    """Run Experiment 5: Fee and Deadweight Loss Analysis."""
    print("=" * 70)
    print("Experiment 5: Fee-Based Break-Even Recovery and Deadweight Loss")
    print("=" * 70)

    os.makedirs("results", exist_ok=True)

    kappa = 1.0
    sv, su = 1.0, 1.0

    # ------------------------------------------------------------------ #
    # 1. Break-even fee and volume at canonical grid                       #
    # ------------------------------------------------------------------ #
    print("\n[1] No-fee volume and break-even fee:")
    se_grid = [0.0, 0.5, 1.0, float(np.sqrt(2)), 2.0, 3.0, 5.0]
    rows = []
    for se in se_grid:
        Q0 = no_fee_volume(su, se)
        U0 = liquidity_trader_volume(su)
        sub = kyle_subsidy(sv, su, se)
        tau = break_even_fee(sv, su, se)
        tau_formula = break_even_fee_formula(sv, su, se)
        tau_check_ok = abs(tau - tau_formula) < 1e-12
        recovery_ok = abs(tau * Q0 - sub) < 1e-12 if se > 0 else abs(sub) < 1e-12
        rows.append({
            "se": se, "Q0": Q0, "U0": U0, "subsidy": sub,
            "tau": tau, "tau_formula": tau_formula,
            "tau_bps": tau * 1e4,
            "tau_check_ok": tau_check_ok,
            "recovery_ok": recovery_ok,
        })
        print(f"  se={se:.3f}: tau*={tau:.6f} ({tau*1e4:.2f}bps), "
              f"Q0={Q0:.4f}, subsidy={sub:.6f}, tau*Q0=subsidy? {recovery_ok}")

    assert all(r["tau_check_ok"] for r in rows), "tau* formulas disagree!"
    assert all(r["recovery_ok"] for r in rows), "tau* does not recover subsidy!"
    print("  Break-even fee fully recovers subsidy in all cases.")

    # ------------------------------------------------------------------ #
    # 2. DWL at break-even                                                 #
    # ------------------------------------------------------------------ #
    print("\n[2] Deadweight loss at tau*:")
    for r in rows:
        se = r["se"]
        tau_star = r["tau"]
        dwl = deadweight_at_breakeven(sv, su, se, kappa)
        ratio = dwl / r["subsidy"] if r["subsidy"] > 0 else float("nan")
        print(f"  se={se:.3f}: DWL={dwl:.6f}, DWL/subsidy={ratio:.4f}")
    print("  (DWL/subsidy should decrease toward 0 as se->0)")

    # ------------------------------------------------------------------ #
    # 3. Small-noise asymptotic checks                                     #
    # ------------------------------------------------------------------ #
    print("\n[3] Small-noise asymptotic accuracy:")
    se_small = [0.01, 0.05, 0.1, 0.2]
    for se in se_small:
        tau_exact = break_even_fee(sv, su, se)
        tau_approx = small_noise_tau_expansion(sv, su, se)
        dwl_exact = deadweight_at_breakeven(sv, su, se, kappa)
        dwl_approx = small_noise_dwl_expansion(sv, su, se, kappa)
        print(f"  se={se:.3f}: tau_exact={tau_exact:.6f}, tau_approx={tau_approx:.6f}, "
              f"DWL_exact={dwl_exact:.8f}, DWL_approx={dwl_approx:.8f}")

    # ------------------------------------------------------------------ #
    # 4. Log-log slope verification                                        #
    # ------------------------------------------------------------------ #
    print("\n[4] Log-log slope check near zero noise:")
    slopes = log_log_slope_check(sv, su, kappa, n_points=30)
    print(f"  Slope |pi_M| ~ se^{slopes['slope_subsidy']:.2f} (expected 2.0)")
    print(f"  Slope tau*  ~ se^{slopes['slope_tau']:.2f} (expected 2.0)")
    print(f"  Slope DWL   ~ se^{slopes['slope_dwl']:.2f} (expected 4.0)")
    assert abs(slopes["slope_subsidy"] - 2.0) < 0.1, f"Subsidy slope mismatch: {slopes['slope_subsidy']}"
    assert abs(slopes["slope_tau"] - 2.0) < 0.1, f"tau* slope mismatch: {slopes['slope_tau']}"
    assert abs(slopes["slope_dwl"] - 4.0) < 0.2, f"DWL slope mismatch: {slopes['slope_dwl']}"
    print("  Scaling orders confirmed.")

    # ------------------------------------------------------------------ #
    # 5. BTC/USDT calibration                                              #
    # ------------------------------------------------------------------ #
    print("\n[5] BTC/USDT Fee Calibration:")
    sv_btc, su_btc = 3000.0, 1000.0
    btc_fee_table = fee_calibration_table(
        sv_btc, su_btc,
        sigma_epsilon_ratios=[0.1, 0.5, 1.0, float(np.sqrt(2)), 2.0],
        kappa=kappa,
    )
    print(btc_fee_table[["sigma_epsilon_ratio","subsidy","tau_star_bps","DWL","DWL_over_subsidy"]].to_string(index=False))

    # Paper's target schedule approximately {1.6, 33, 92, 132, 173} bps
    target_bps = [1.6, 33, 92, 132, 173]
    print("\nComparison to target schedule (order of magnitude):")
    for i, tgt in enumerate(target_bps):
        row = btc_fee_table.iloc[i]
        ratio = row["tau_star_bps"] / tgt if tgt > 0 else float("nan")
        print(f"  ratio={row['sigma_epsilon_ratio']:.3f}: tau*={row['tau_star_bps']:.1f}bps, target={tgt}bps, ratio={ratio:.2f}")

    # ------------------------------------------------------------------ #
    # 6. CARA robustness                                                   #
    # ------------------------------------------------------------------ #
    print("\n[6] CARA robustness module:")
    gamma = 0.001
    kappa_cara = cara_kappa(gamma, su, sv)
    print(f"  CARA kappa = {kappa_cara:.4f}")
    for se in [0.1, 0.5, 1.0]:
        dwl_cara = cara_deadweight(sv, su, se, gamma)
        dwl_exact = deadweight_at_breakeven(sv, su, se, kappa_cara)
        print(f"  se={se:.1f}: CARA formula={dwl_cara:.8f}, "
              f"reduced-form (CARA kappa)={dwl_exact:.8f}, "
              f"match={abs(dwl_cara - dwl_exact) < 1e-8}")

    # Save
    pd.DataFrame(rows).to_csv("results/exp5_fee_table.csv", index=False)
    btc_fee_table.to_csv("results/exp5_btc_fee_calibration.csv", index=False)
    print("\nResults saved to results/exp5_fee_table.csv")
    print("Results saved to results/exp5_btc_fee_calibration.csv")


if __name__ == "__main__":
    run_exp5()
