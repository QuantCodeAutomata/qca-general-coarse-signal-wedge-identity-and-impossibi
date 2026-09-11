"""
Experiment 3: Glosten-Milgrom Model with Binary Direction-Flipping Privacy Channel.

Validates quotes, spread, P&Ls, weighted zero-sum, executed-price wedge, and
non-equivalence of single-price residual covariance in this model.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from src.glosten_milgrom import (
    gm_quotes,
    gm_exact_pnls,
    gm_weighted_zero_sum_check,
    gm_executed_price_wedge,
    gm_single_price_residual,
    enumerate_gm_outcomes,
    gm_parameter_sweep,
    gm_dp_interpretation,
)


def run_exp3() -> None:
    """Run Experiment 3: Glosten-Milgrom Model."""
    print("=" * 70)
    print("Experiment 3: GM Model with Binary Direction-Flipping Privacy")
    print("=" * 70)

    os.makedirs("results", exist_ok=True)

    v_H, v_L, mu = 1.5, 0.5, 0.5
    Delta = v_H - v_L

    # ------------------------------------------------------------------ #
    # 1. Core formula checks at key eta values                            #
    # ------------------------------------------------------------------ #
    print("\n[1] Core formula checks:")
    eta_checks = [0.0, 0.1, 0.25, 0.5]
    rows = []
    for eta in eta_checks:
        ask, bid, spread = gm_quotes(v_H, v_L, mu, eta)
        pnls = gm_exact_pnls(v_H, v_L, mu, eta)
        wedge = gm_executed_price_wedge(v_H, v_L, mu, eta)
        sp_residual = gm_single_price_residual(v_H, v_L, mu, eta)
        zero_sum = gm_weighted_zero_sum_check(v_H, v_L, mu, eta)

        # Expected formulas
        spread_expected = mu * (1 - 2 * eta) * Delta
        subsidy_expected = mu * eta * Delta
        wedge_equals_piM = abs(wedge - pnls["pi_M"]) < 1e-12
        sp_ne_piM = abs(sp_residual - pnls["pi_M"]) > 1e-8 if eta > 0 else True

        rows.append({
            "eta": eta,
            "ask": ask,
            "bid": bid,
            "spread": spread,
            "spread_formula": spread_expected,
            "spread_ok": abs(spread - spread_expected) < 1e-12,
            "pi_I": pnls["pi_I"],
            "pi_N": pnls["pi_N"],
            "pi_M": pnls["pi_M"],
            "subsidy": abs(pnls["pi_M"]),
            "subsidy_expected": subsidy_expected,
            "subsidy_ok": abs(abs(pnls["pi_M"]) - subsidy_expected) < 1e-12,
            "executed_wedge": wedge,
            "wedge_eq_piM": wedge_equals_piM,
            "single_price_residual": sp_residual,
            "sp_ne_piM": sp_ne_piM,
            "weighted_zero_sum": zero_sum,
        })

    df = pd.DataFrame(rows)
    print(df[["eta","ask","bid","spread","spread_ok","pi_M","subsidy_ok","wedge_eq_piM","sp_ne_piM","weighted_zero_sum"]].to_string(index=False))

    # Assertions
    assert all(df["spread_ok"]), "Spread formula failed!"
    assert all(df["subsidy_ok"]), "Subsidy formula failed!"
    assert all(df["wedge_eq_piM"]), "Executed-price wedge != pi_M!"
    assert all(df["weighted_zero_sum"]), "Weighted zero-sum accounting failed!"

    # ------------------------------------------------------------------ #
    # 2. Boundary benchmarks                                               #
    # ------------------------------------------------------------------ #
    print("\n[2] Boundary benchmarks:")
    # eta=0: no privacy
    ask0, bid0, spread0 = gm_quotes(v_H, v_L, mu, 0.0)
    pnl0 = gm_exact_pnls(v_H, v_L, mu, 0.0)
    print(f"  eta=0: spread={spread0:.4f} (expected {mu*Delta:.4f}), "
          f"|pi_M|={abs(pnl0['pi_M']):.4f} (expected 0.0)")
    assert abs(pnl0["pi_M"]) < 1e-12, "eta=0 should give zero subsidy!"

    # eta=0.5: maximal degradation
    ask5, bid5, spread5 = gm_quotes(v_H, v_L, mu, 0.5)
    pnl5 = gm_exact_pnls(v_H, v_L, mu, 0.5)
    print(f"  eta=0.5: spread={spread5:.4f} (expected 0.0), "
          f"|pi_M|={abs(pnl5['pi_M']):.4f} (expected {mu*Delta/2:.4f})")
    assert abs(spread5) < 1e-12, "eta=0.5 should give zero spread!"
    assert abs(abs(pnl5["pi_M"]) - mu * Delta / 2) < 1e-12, "eta=0.5 subsidy formula failed!"

    # ------------------------------------------------------------------ #
    # 3. Non-equivalence demonstration                                     #
    # ------------------------------------------------------------------ #
    print("\n[3] Non-equivalence of single-price residual covariance:")
    print("  eta | pi_M     | -Cov(v-E[v|dtilde],y) | Equal?")
    for eta in [0.1, 0.25, 0.5]:
        piM = gm_exact_pnls(v_H, v_L, mu, eta)["pi_M"]
        sp = gm_single_price_residual(v_H, v_L, mu, eta)
        equal = abs(piM - sp) < 1e-10
        print(f"  {eta:.2f} | {piM:.4f}   | {sp:.4f}                | {equal} (should be False)")

    # ------------------------------------------------------------------ #
    # 4. Full state enumeration check                                      #
    # ------------------------------------------------------------------ #
    print("\n[4] Full state enumeration (eta=0.2):")
    outcomes = enumerate_gm_outcomes(v_H, v_L, mu, 0.2)
    total_prob = outcomes["prob"].sum()
    E_maker = (outcomes["maker_pnl"] * outcomes["prob"]).sum()
    E_informed = (outcomes["informed_pnl"] * outcomes["prob"]).sum()
    E_noise = (outcomes["noise_pnl"] * outcomes["prob"]).sum()
    print(f"  Total probability (should=1): {total_prob:.6f}")
    print(f"  E[maker P&L]: {E_maker:.6f}, analytical: {gm_exact_pnls(v_H,v_L,mu,0.2)['pi_M']:.6f}")
    print(f"  E[informed P&L]: {E_informed:.6f}")
    print(f"  E[noise P&L]: {E_noise:.6f}")
    assert abs(total_prob - 1.0) < 1e-12, "Probabilities must sum to 1!"
    assert abs(E_maker - gm_exact_pnls(v_H, v_L, mu, 0.2)["pi_M"]) < 1e-12, \
        "Enumerated maker P&L doesn't match formula!"

    # ------------------------------------------------------------------ #
    # 5. Parameter sweep and DP interpretation                            #
    # ------------------------------------------------------------------ #
    sweep = gm_parameter_sweep(v_H, v_L, mu)
    dp = gm_dp_interpretation(v_H, v_L, mu)

    print(f"\n[5] Parameter sweep: {len(sweep)} eta values computed")
    print(f"  Spread at eta=0: {sweep.iloc[0]['spread']:.4f}, at eta=0.5: {sweep.iloc[-1]['spread']:.4f}")
    print(f"  Subsidy at eta=0: {sweep.iloc[0]['subsidy']:.4f}, at eta=0.5: {sweep.iloc[-1]['subsidy']:.4f}")

    # Save results
    sweep.to_csv("results/exp3_gm_sweep.csv", index=False)
    dp.to_csv("results/exp3_gm_dp.csv", index=False)
    df.to_csv("results/exp3_gm_checks.csv", index=False)
    print("\nResults saved to results/exp3_gm_sweep.csv")
    print("Results saved to results/exp3_gm_dp.csv")
    print("Results saved to results/exp3_gm_checks.csv")


if __name__ == "__main__":
    run_exp3()
