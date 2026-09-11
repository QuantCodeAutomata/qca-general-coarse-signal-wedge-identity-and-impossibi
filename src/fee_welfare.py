"""
Exp 5: Fee-Based Break-Even Recovery and Deadweight Loss under Privacy.

Reproduces partial-equilibrium welfare analysis: the privacy subsidy is a
gross transfer recoverable by a proportional fee, and the true welfare
deadweight arises through fee-induced volume distortion.

Key formulas (holding lambda fixed at lambda_0):
    Q(0) = sqrt(2/pi) * (sigma_u + sqrt(sigma_u^2 + sigma_epsilon^2))
    U(0) = sqrt(2/pi) * sigma_u
    tau* = |pi_M| / Q(0)
    DWL(tau*) = 0.5 * kappa * U(0) * tau*^2

Small-noise asymptotics:
    |pi_M| = O(sigma_epsilon^2)
    tau*   = O(sigma_epsilon^2)
    DWL    = O(sigma_epsilon^4)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.kyle_model import kyle_subsidy


def no_fee_volume(sigma_u: float, sigma_epsilon: float) -> float:
    """Expected total traded volume at zero fee.

    Q(0) = sqrt(2/pi) * (sigma_u + sqrt(sigma_u^2 + sigma_epsilon^2))

    Parameters
    ----------
    sigma_u, sigma_epsilon : float

    Returns
    -------
    float
        Expected total volume Q(0).
    """
    sc = np.sqrt(sigma_u**2 + sigma_epsilon**2)
    return np.sqrt(2.0 / np.pi) * (sigma_u + sc)


def liquidity_trader_volume(sigma_u: float) -> float:
    """Expected noise-trader volume at zero fee.

    U(0) = sqrt(2/pi) * sigma_u

    Parameters
    ----------
    sigma_u : float

    Returns
    -------
    float
    """
    return np.sqrt(2.0 / np.pi) * sigma_u


def break_even_fee(
    sigma_v: float, sigma_u: float, sigma_epsilon: float
) -> float:
    """Break-even fee tau* = |pi_M| / Q(0).

    Parameters
    ----------
    sigma_v, sigma_u, sigma_epsilon : float

    Returns
    -------
    float
        tau* (proportional fee in same units as price).
    """
    if sigma_epsilon == 0.0:
        return 0.0
    subsidy = kyle_subsidy(sigma_v, sigma_u, sigma_epsilon)
    vol = no_fee_volume(sigma_u, sigma_epsilon)
    return subsidy / vol


def break_even_fee_formula(
    sigma_v: float, sigma_u: float, sigma_epsilon: float
) -> float:
    """Explicit analytical formula for tau*.

    tau* = sqrt(2*pi) * sigma_v * sigma_epsilon^2
           / (4 * sqrt(sigma_u^2 + sigma_epsilon^2) * (sigma_u + sqrt(sigma_u^2 + sigma_epsilon^2)))

    Parameters
    ----------
    sigma_v, sigma_u, sigma_epsilon : float

    Returns
    -------
    float
    """
    if sigma_epsilon == 0.0:
        return 0.0
    sc = np.sqrt(sigma_u**2 + sigma_epsilon**2)
    numerator = np.sqrt(2.0 * np.pi) * sigma_v * sigma_epsilon**2
    denominator = 4.0 * sc * (sigma_u + sc)
    return numerator / denominator


def deadweight_loss(tau: float, sigma_u: float, kappa: float) -> float:
    """Harberger-style deadweight loss from the fee.

    DWL(tau) = 0.5 * kappa * U(0) * tau^2

    Parameters
    ----------
    tau : float
        Fee level.
    sigma_u : float
    kappa : float
        Liquidity semi-elasticity of demand.

    Returns
    -------
    float
    """
    U0 = liquidity_trader_volume(sigma_u)
    return 0.5 * kappa * U0 * tau**2


def deadweight_at_breakeven(
    sigma_v: float, sigma_u: float, sigma_epsilon: float, kappa: float
) -> float:
    """Deadweight loss evaluated at the break-even fee tau*.

    DWL(tau*) = sqrt(2*pi)*kappa*sigma_u*sigma_v^2*sigma_epsilon^4
                / (16*(sigma_u^2+sigma_epsilon^2)*(sigma_u+sqrt(sigma_u^2+sigma_epsilon^2))^2)

    Parameters
    ----------
    sigma_v, sigma_u, sigma_epsilon, kappa : float

    Returns
    -------
    float
    """
    if sigma_epsilon == 0.0:
        return 0.0
    tau_star = break_even_fee(sigma_v, sigma_u, sigma_epsilon)
    return deadweight_loss(tau_star, sigma_u, kappa)


def small_noise_tau_expansion(
    sigma_v: float, sigma_u: float, sigma_epsilon: float
) -> float:
    """Leading-order small-noise expansion of tau*.

    tau* ~ sqrt(2*pi) * sigma_v * sigma_epsilon^2 / (8 * sigma_u^2)

    Parameters
    ----------
    sigma_v, sigma_u, sigma_epsilon : float

    Returns
    -------
    float
    """
    return np.sqrt(2.0 * np.pi) * sigma_v * sigma_epsilon**2 / (8.0 * sigma_u**2)


def small_noise_dwl_expansion(
    sigma_v: float, sigma_u: float, sigma_epsilon: float, kappa: float
) -> float:
    """Leading-order small-noise expansion of DWL(tau*).

    DWL(tau*) ~ sqrt(2*pi)*kappa*sigma_v^2*sigma_epsilon^4 / (64*sigma_u^3)

    Parameters
    ----------
    sigma_v, sigma_u, sigma_epsilon, kappa : float

    Returns
    -------
    float
    """
    return (
        np.sqrt(2.0 * np.pi)
        * kappa
        * sigma_v**2
        * sigma_epsilon**4
        / (64.0 * sigma_u**3)
    )


def log_log_slope_check(
    sigma_v: float,
    sigma_u: float,
    kappa: float,
    n_points: int = 30,
) -> dict:
    """Verify log-log slopes of |pi_M|, tau*, and DWL near sigma_epsilon=0.

    Uses a very small sigma_epsilon grid to numerically estimate slopes.

    Parameters
    ----------
    sigma_v, sigma_u, kappa : float
    n_points : int
        Number of grid points.

    Returns
    -------
    dict
        Keys: slope_subsidy (expected ~2), slope_tau (expected ~2),
              slope_dwl (expected ~4), sigma_epsilon_grid.
    """
    se_grid = np.logspace(-4, -1, n_points)
    subsidies = np.array([kyle_subsidy(sigma_v, sigma_u, se) for se in se_grid])
    taus = np.array([break_even_fee(sigma_v, sigma_u, se) for se in se_grid])
    dwls = np.array([deadweight_at_breakeven(sigma_v, sigma_u, se, kappa) for se in se_grid])

    log_se = np.log(se_grid)

    # Linear regression of log(metric) on log(se_grid)
    def slope(y: np.ndarray) -> float:
        valid = y > 0
        if valid.sum() < 2:
            return float("nan")
        coeffs = np.polyfit(log_se[valid], np.log(y[valid]), 1)
        return float(coeffs[0])

    return {
        "slope_subsidy": slope(subsidies),
        "slope_tau": slope(taus),
        "slope_dwl": slope(dwls),
        "sigma_epsilon_grid": se_grid,
        "subsidies": subsidies,
        "taus": taus,
        "dwls": dwls,
    }


def fee_calibration_table(
    sigma_v: float,
    sigma_u: float,
    sigma_epsilon_ratios: list[float],
    kappa: float = 1.0,
) -> pd.DataFrame:
    """Generate a fee calibration table for given sigma_epsilon/sigma_u ratios.

    Parameters
    ----------
    sigma_v, sigma_u : float
    sigma_epsilon_ratios : list[float]
        Ratios sigma_epsilon/sigma_u.
    kappa : float

    Returns
    -------
    pd.DataFrame
        Columns: ratio, sigma_epsilon, subsidy, tau_star, tau_star_bps,
                 DWL, DWL_over_subsidy.
    """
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
                "subsidy": sub,
                "tau_star": tau,
                "tau_star_bps": tau * 1e4,
                "DWL": dwl,
                "DWL_over_subsidy": dwl / sub if sub > 0 else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def cara_kappa(gamma: float, sigma_u: float, sigma_v: float) -> float:
    """CARA-microfounded liquidity semi-elasticity.

    kappa = sqrt(pi/2) / (gamma * sigma_u * sigma_v^2)

    Parameters
    ----------
    gamma : float
        Risk aversion coefficient.
    sigma_u, sigma_v : float

    Returns
    -------
    float
        Microfounded kappa.
    """
    return np.sqrt(np.pi / 2.0) / (gamma * sigma_u * sigma_v**2)


def cara_deadweight(
    sigma_v: float,
    sigma_u: float,
    sigma_epsilon: float,
    gamma: float,
) -> float:
    """Closed-form CARA deadweight loss.

    DWL(tau*) = pi * sigma_epsilon^4 / (64 * gamma * sigma_u^4)

    Parameters
    ----------
    sigma_v, sigma_u, sigma_epsilon, gamma : float

    Returns
    -------
    float
    """
    if sigma_epsilon == 0.0:
        return 0.0
    return np.pi * sigma_epsilon**4 / (64.0 * gamma * sigma_u**4)
