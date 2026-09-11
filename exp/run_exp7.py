"""
Experiment 7: Appendix Numerical Reproduction, Comparative Plots, and LVR
Correspondence Checks.

Generates all tables, figures, and discrepancy reports.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from src.reporting import (
    make_dimensionless_table,
    make_btc_calibration_table,
    make_gm_sweep_table,
    compute_lvr_correspondence,
    generate_discrepancy_report,
)
from src.kyle_model import (
    kyle_equilibrium,
    kyle_subsidy,
    kyle_first_derivative,
    kyle_inflection_point,
)
from src.kyle_back_ct import ct_kyle_pnls
from src.glosten_milgrom import gm_parameter_sweep
from src.fee_welfare import break_even_fee, deadweight_at_breakeven
from src.endogenous_privacy import (
    dp_constant,
    deadweight_coefficient,
    welfare_grid,
    optimal_sigma_epsilon,
    lambda_elasticity_amplification,
)


def run_exp7() -> None:
    """Run Experiment 7: Appendix Numerical Reproduction and Plots."""
    print("=" * 70)
    print("Experiment 7: Appendix Numerical Reproduction and Comparative Plots")
    print("=" * 70)

    os.makedirs("results", exist_ok=True)

    # ------------------------------------------------------------------ #
    # 1. Dimensionless table                                               #
    # ------------------------------------------------------------------ #
    print("\n[1] Dimensionless Table (sigma_v = sigma_u = 1):")
    dim_table = make_dimensionless_table()
    print(dim_table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    paper_targets = [
        (0.000, 0.500, 1.000, 0.000),
        (0.500, 0.447, 1.118, 0.112),
        (1.000, 0.354, 1.414, 0.354),
        (float(np.sqrt(2)), 0.289, 1.732, 0.577),
        (2.000, 0.224, 2.236, 0.894),
        (3.000, 0.158, 3.162, 1.423),
        (5.000, 0.098, 5.099, 2.451),
    ]
    all_pass = True
    for i, (_, lam_t, bet_t, sub_t) in enumerate(paper_targets):
        row = dim_table.iloc[i]
        ok = abs(row["lambda"] - lam_t) <= 0.001 and abs(row["beta"] - bet_t) <= 0.001 and abs(row["subsidy"] - sub_t) <= 0.001
        if not ok:
            all_pass = False
    print(f"\n  All paper targets matched: {all_pass}")
    dim_table.to_csv("results/exp7_dimensionless_table.csv", index=False)

    # ------------------------------------------------------------------ #
    # 2. Subsidy curve with inflection annotation (Figure 1 analog)        #
    # ------------------------------------------------------------------ #
    print("\n[2] Subsidy curve plot (Figure 1 analog):")
    se_cont = np.linspace(0.0, 5.0, 500)
    subsidy_curve = np.array([kyle_subsidy(1.0, 1.0, se) for se in se_cont])
    inflection = kyle_inflection_point(1.0)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(se_cont, subsidy_curve, "b-", linewidth=2, label=r"$|\pi_M|(\sigma_\epsilon)$")
    ax.axvline(inflection, color="r", linestyle="--", label=f"Inflection at $\sqrt{{2}}$ = {inflection:.3f}")
    ax.set_xlabel(r"$\sigma_\epsilon$ (privacy noise std dev)")
    ax.set_ylabel(r"$|\pi_M|$ (maker subsidy)")
    ax.set_title("Privacy Subsidy vs Noise Level (Kyle, $\sigma_v=\sigma_u=1$)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("results/exp7_subsidy_curve.png", dpi=150)
    plt.close(fig)
    print("  Saved: results/exp7_subsidy_curve.png")

    # ------------------------------------------------------------------ #
    # 3. BTC calibration table                                             #
    # ------------------------------------------------------------------ #
    print("\n[3] BTC/USDT Calibration Table:")
    btc_table = make_btc_calibration_table()
    print(btc_table[["sigma_epsilon_ratio","subsidy_usd","tau_star_bps"]].to_string(index=False))
    btc_table.to_csv("results/exp7_btc_calibration.csv", index=False)

    # ------------------------------------------------------------------ #
    # 4. GM structural plots                                               #
    # ------------------------------------------------------------------ #
    print("\n[4] GM structural plots (spread and subsidy vs eta):")
    gm_sweep = gm_parameter_sweep(v_H=1.5, v_L=0.5, mu=0.5)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(gm_sweep["eta"], gm_sweep["spread"], "b-", linewidth=2)
    axes[0].set_xlabel(r"$\eta$ (flip probability)")
    axes[0].set_ylabel("Spread")
    axes[0].set_title("GM Spread vs Privacy Noise $\eta$")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(gm_sweep["eta"], gm_sweep["subsidy"], "r-", linewidth=2)
    axes[1].set_xlabel(r"$\eta$ (flip probability)")
    axes[1].set_ylabel(r"$|\pi_M^{GM}|$ (subsidy)")
    axes[1].set_title("GM Privacy Subsidy vs $\eta$")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(r"Glosten-Milgrom: $v_H=1.5, v_L=0.5, \mu=0.5, \Delta=1$")
    fig.tight_layout()
    fig.savefig("results/exp7_gm_plots.png", dpi=150)
    plt.close(fig)
    print("  Saved: results/exp7_gm_plots.png")

    gm_sweep.to_csv("results/exp7_gm_sweep.csv", index=False)

    # ------------------------------------------------------------------ #
    # 5. CT vs single-period subsidy comparison                            #
    # ------------------------------------------------------------------ #
    print("\n[5] CT vs single-period factor-of-two plot:")
    se_vals = np.linspace(0.0, 3.0, 200)
    ct_subs = np.array([abs(ct_kyle_pnls(1.0, 1.0, se)["Pi_M"]) for se in se_vals])
    sp_subs = np.array([kyle_subsidy(1.0, 1.0, se) for se in se_vals])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(se_vals, ct_subs, "b-", linewidth=2, label="CT (T=1) $|\\Pi_M|$")
    ax.plot(se_vals, sp_subs, "r--", linewidth=2, label="Single-period $|\\pi_M|$")
    ax.plot(se_vals, 2 * sp_subs, "g:", linewidth=1.5, label=r"$2 \times |$single-period$|$")
    ax.set_xlabel(r"$\sigma_\epsilon$")
    ax.set_ylabel("Maker Subsidy")
    ax.set_title("CT vs Single-Period Subsidy ($\sigma_v=\sigma_u=1$)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("results/exp7_ct_vs_sp.png", dpi=150)
    plt.close(fig)
    print("  Saved: results/exp7_ct_vs_sp.png")

    # ------------------------------------------------------------------ #
    # 6. Deadweight vs sigma_epsilon                                       #
    # ------------------------------------------------------------------ #
    print("\n[6] Deadweight vs sigma_epsilon (quartic vs quadratic scaling):")
    kappa = 1.0
    se_range = np.linspace(0.01, 3.0, 300)
    subs = np.array([kyle_subsidy(1.0, 1.0, se) for se in se_range])
    dwls = np.array([deadweight_at_breakeven(1.0, 1.0, se, kappa) for se in se_range])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(se_range, subs, "b-", linewidth=2, label=r"$|\pi_M|$ (subsidy, $\sim \sigma_\epsilon^2$)")
    ax.semilogy(se_range, dwls, "r-", linewidth=2, label=r"DWL($\tau^*$) ($\sim \sigma_\epsilon^4$)")
    ax.set_xlabel(r"$\sigma_\epsilon$")
    ax.set_ylabel("Magnitude (log scale)")
    ax.set_title("Subsidy vs Deadweight Loss ($\sigma_v=\sigma_u=1, \kappa=1$)")
    ax.legend()
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig("results/exp7_dwl_vs_subsidy.png", dpi=150)
    plt.close(fig)
    print("  Saved: results/exp7_dwl_vs_subsidy.png")

    # ------------------------------------------------------------------ #
    # 7. Endogenous privacy welfare objective                              #
    # ------------------------------------------------------------------ #
    print("\n[7] Endogenous privacy: welfare objective plot:")
    b, DDP, delta_dp = 0.5, 1.0, 0.01
    kappa_ep = 0.1
    sv_ep, su_ep = 1.0, 1.0
    c = dp_constant(DDP, delta_dp)
    A = deadweight_coefficient(kappa_ep, sv_ep, su_ep)
    sigma_star = optimal_sigma_epsilon(b, c, A)

    se_grid_ep = np.logspace(-2, 1, 300)
    W_vals = welfare_grid(se_grid_ep, b, c, A)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogx(se_grid_ep, W_vals, "b-", linewidth=2)
    ax.axvline(sigma_star, color="r", linestyle="--",
               label=f"$\sigma^*_\epsilon = {sigma_star:.3f}$")
    ax.set_xlabel(r"$\sigma_\epsilon$ (log scale)")
    ax.set_ylabel(r"$W(\sigma_\epsilon)$ (welfare)")
    ax.set_title("Endogenous Privacy: Welfare Objective")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("results/exp7_endogenous_welfare.png", dpi=150)
    plt.close(fig)
    print("  Saved: results/exp7_endogenous_welfare.png")

    # ------------------------------------------------------------------ #
    # 8. Elasticity amplification vs theta                                 #
    # ------------------------------------------------------------------ #
    print("\n[8] Lambda elasticity amplification vs theta:")
    theta_vals = np.logspace(-2, 2, 200)
    lambda_els = np.array([lambda_elasticity_amplification(th) for th in theta_vals])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogx(theta_vals, lambda_els, "b-", linewidth=2)
    ax.axhline(1.0, color="k", linestyle=":", alpha=0.7, label="Lower bound = 1")
    ax.axhline(7.0 / 5.0, color="r", linestyle=":", alpha=0.7, label="Upper bound = 7/5")
    ax.set_xlabel(r"$\theta = (\sigma^*_\epsilon / \sigma_u)^2$ (log scale)")
    ax.set_ylabel(r"$d \ln \lambda^* / d \ln \sigma_v$")
    ax.set_title("Price-Impact Elasticity Amplification under Endogenous Privacy")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0.9, 1.5)
    fig.tight_layout()
    fig.savefig("results/exp7_elasticity_amplification.png", dpi=150)
    plt.close(fig)
    print("  Saved: results/exp7_elasticity_amplification.png")

    # ------------------------------------------------------------------ #
    # 9. LVR correspondence                                               #
    # ------------------------------------------------------------------ #
    print("\n[9] LVR-style privacy rate factorization:")
    se_lvr = np.linspace(0.0, 3.0, 200)
    lvr_vals = np.array([compute_lvr_correspondence(1.0, 1.0, se) for se in se_lvr])
    sp_subs2 = np.array([kyle_subsidy(1.0, 1.0, se) for se in se_lvr])
    print(f"  l_priv / (single-period subsidy) should be constant 2:")
    nonzero = se_lvr > 0.01
    ratios = lvr_vals[nonzero] / sp_subs2[nonzero]
    print(f"  min ratio={ratios.min():.4f}, max ratio={ratios.max():.4f}")
    assert np.all(np.abs(ratios - 2.0) < 1e-10), "LVR correspondence ratio not 2!"

    lvr_df = pd.DataFrame({"sigma_epsilon": se_lvr, "l_priv": lvr_vals, "single_period_subsidy": sp_subs2})
    lvr_df.to_csv("results/exp7_lvr_correspondence.csv", index=False)

    # ------------------------------------------------------------------ #
    # 10. Discrepancy report                                               #
    # ------------------------------------------------------------------ #
    print("\n[10] Discrepancy report (exact vs asymptotic):")
    disc_report = generate_discrepancy_report()
    print(disc_report.iloc[[0, 10, 20, 30, 40, 49]][
        ["sigma_epsilon", "subsidy_exact", "abs_err_small", "abs_err_large"]
    ].to_string(index=False))
    disc_report.to_csv("results/exp7_discrepancy_report.csv", index=False)

    print("\nAll results saved to results/ directory.")


if __name__ == "__main__":
    run_exp7()
