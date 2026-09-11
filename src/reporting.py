"""
Exp 7: Reporting utilities for appendix numerical reproduction and comparative plots.

Orchestrates formulas from model-specific modules and generates tables, figures,
and discrepancy reports.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.kyle_model import (
    kyle_equilibrium,
    kyle_subsidy,
    kyle_small_noise_asymptotic,
    kyle_large_noise_asymptotic,
)
from src.glosten_milgrom import gm_quotes, gm_exact_pnls
from src.fee_welfare import break_even_fee, deadweight_at_breakeven


def make_dimensionless_table(
    sigma_epsilon_values: list[float] | None = None,
    sigma_v: float = 1.0,
    sigma_u: float = 1.0,
) -> pd.DataFrame:
    """Generate the Kyle appendix dimensionless table.

    Parameters
    ----------
    sigma_epsilon_values : list[float] | None
    sigma_v, sigma_u : float

    Returns
    -------
    pd.DataFrame
        Columns: sigma_epsilon, lambda, beta, subsidy.
    """
    if sigma_epsilon_values is None:
        sigma_epsilon_values = [0.0, 0.5, 1.0, float(np.sqrt(2)), 2.0, 3.0, 5.0]

    rows = []
    for se in sigma_epsilon_values:
        eq = kyle_equilibrium(sigma_v, sigma_u, se)
        sub = kyle_subsidy(sigma_v, sigma_u, se)
        rows.append(
            {
                "sigma_epsilon": round(se, 4),
                "lambda": round(eq["lambda_0"], 3),
                "beta": round(eq["beta_0"], 3),
                "subsidy": round(sub, 3),
            }
        )
    return pd.DataFrame(rows)


def make_btc_calibration_table(
    sigma_epsilon_ratios: list[float] | None = None,
    sigma_v: float = 3000.0,
    sigma_u: float = 1000.0,
    p_0: float = 60_000.0,
    kappa: float = 1.0,
) -> pd.DataFrame:
    """BTC/USDT calibration table.

    Parameters
    ----------
    sigma_epsilon_ratios : list[float] | None
        Ratios sigma_epsilon/sigma_u. Default: {0.1, 0.5, 1, sqrt(2), 2}.
    sigma_v, sigma_u, p_0, kappa : float

    Returns
    -------
    pd.DataFrame
    """
    if sigma_epsilon_ratios is None:
        sigma_epsilon_ratios = [0.1, 0.5, 1.0, float(np.sqrt(2)), 2.0]

    rows = []
    for r in sigma_epsilon_ratios:
        se = r * sigma_u
        sub = kyle_subsidy(sigma_v, sigma_u, se)
        tau = break_even_fee(sigma_v, sigma_u, se)
        dwl = deadweight_at_breakeven(sigma_v, sigma_u, se, kappa)
        rows.append(
            {
                "sigma_epsilon_ratio": r,
                "sigma_epsilon": se,
                "subsidy_usd": round(sub, 0),
                "subsidy_normalized": round(sub / (sigma_v * sigma_u), 4),
                "tau_star": tau,
                "tau_star_bps": round(tau * 1e4, 1),
                "DWL": dwl,
            }
        )
    return pd.DataFrame(rows)


def make_gm_sweep_table(
    eta_values: list[float] | None = None,
    v_H: float = 1.5,
    v_L: float = 0.5,
    mu: float = 0.5,
) -> pd.DataFrame:
    """GM parameter sweep table.

    Parameters
    ----------
    eta_values : list[float] | None
    v_H, v_L, mu : float

    Returns
    -------
    pd.DataFrame
    """
    if eta_values is None:
        eta_values = [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5]

    rows = []
    for eta in eta_values:
        ask, bid, spread = gm_quotes(v_H, v_L, mu, eta)
        pnls = gm_exact_pnls(v_H, v_L, mu, eta)
        rows.append(
            {
                "eta": eta,
                "ask": ask,
                "bid": bid,
                "spread": spread,
                "pi_I": pnls["pi_I"],
                "pi_N": pnls["pi_N"],
                "pi_M": pnls["pi_M"],
                "subsidy": abs(pnls["pi_M"]),
            }
        )
    return pd.DataFrame(rows)


def compute_lvr_correspondence(
    sigma_v: float, sigma_u: float, sigma_epsilon: float
) -> float:
    """Compute privacy rate / LVR-style factorization.

    l_priv = sigma_epsilon^2 * sigma_v / sqrt(sigma_u^2 + sigma_epsilon^2)

    Note: The cumulative CT subsidy is |Pi_M| = l_priv (at T=1),
    and the single-period subsidy is |pi_M| = l_priv / 2.

    Parameters
    ----------
    sigma_v, sigma_u, sigma_epsilon : float

    Returns
    -------
    float
    """
    sc = np.sqrt(sigma_u**2 + sigma_epsilon**2)
    return sigma_epsilon**2 * sigma_v / sc


def generate_discrepancy_report(
    sigma_epsilon_values: list[float] | None = None,
    sigma_v: float = 1.0,
    sigma_u: float = 1.0,
) -> pd.DataFrame:
    """Compare exact formulas, asymptotic approximations for the dimensionless case.

    Parameters
    ----------
    sigma_epsilon_values : list[float] | None
    sigma_v, sigma_u : float

    Returns
    -------
    pd.DataFrame
        Columns: sigma_epsilon, subsidy_exact, subsidy_small_noise, subsidy_large_noise,
                 err_small, err_large.
    """
    if sigma_epsilon_values is None:
        sigma_epsilon_values = list(np.linspace(0.01, 5.0, 50))

    rows = []
    for se in sigma_epsilon_values:
        exact = kyle_subsidy(sigma_v, sigma_u, se)
        small = kyle_small_noise_asymptotic(sigma_v, sigma_u, se)
        large = kyle_large_noise_asymptotic(sigma_v, se)
        rows.append(
            {
                "sigma_epsilon": se,
                "subsidy_exact": exact,
                "subsidy_small_noise_approx": small,
                "subsidy_large_noise_approx": large,
                "abs_err_small": abs(exact - small),
                "abs_err_large": abs(exact - large),
                "rel_err_small": abs(exact - small) / exact if exact > 0 else float("nan"),
                "rel_err_large": abs(exact - large) / exact if exact > 0 else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def format_table_display(df: pd.DataFrame, decimals: int = 3) -> str:
    """Format DataFrame for display with consistent decimal places.

    Parameters
    ----------
    df : pd.DataFrame
    decimals : int

    Returns
    -------
    str
        Formatted string.
    """
    return df.to_string(float_format=lambda x: f"{x:.{decimals}f}", index=False)
