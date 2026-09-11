"""
Exp 2: Single-Period Kyle Model with Additive Gaussian Privacy Noise.

Reproduces closed-form equilibrium, P&Ls, privacy subsidy, comparative statics,
asymptotic orders, appendix dimensionless table, and BTC/USDT-style calibration.

Reference formulas:
    lambda_0 = sigma_v / (2 * sqrt(sigma_u^2 + sigma_epsilon^2))
    beta_0   = sqrt(sigma_u^2 + sigma_epsilon^2) / sigma_v
    pi_I     = 0.5 * sigma_v * sqrt(sigma_u^2 + sigma_epsilon^2)
    pi_N     = -(sigma_v * sigma_u^2) / (2 * sqrt(sigma_u^2 + sigma_epsilon^2))
    pi_M     = -(sigma_v * sigma_epsilon^2) / (2 * sqrt(sigma_u^2 + sigma_epsilon^2))
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray


def _sigma_combined(sigma_u: float, sigma_epsilon: float) -> float:
    """Compute sqrt(sigma_u^2 + sigma_epsilon^2)."""
    return float(np.sqrt(sigma_u**2 + sigma_epsilon**2))


def kyle_equilibrium(
    sigma_v: float, sigma_u: float, sigma_epsilon: float
) -> dict[str, float]:
    """Compute single-period Kyle equilibrium with Gaussian privacy noise.

    Parameters
    ----------
    sigma_v : float
        Fundamental value standard deviation.
    sigma_u : float
        Noise trader order flow standard deviation.
    sigma_epsilon : float
        Privacy noise standard deviation (>= 0).

    Returns
    -------
    dict
        Keys: lambda_0, beta_0, lambda_beta_product (should equal 0.5).
    """
    assert sigma_v > 0, "sigma_v must be positive"
    assert sigma_u > 0, "sigma_u must be positive"
    assert sigma_epsilon >= 0, "sigma_epsilon must be non-negative"

    sc = _sigma_combined(sigma_u, sigma_epsilon)
    lambda_0 = sigma_v / (2.0 * sc)
    beta_0 = sc / sigma_v
    return {
        "lambda_0": lambda_0,
        "beta_0": beta_0,
        "lambda_beta_product": lambda_0 * beta_0,
    }


def kyle_pnls(
    sigma_v: float, sigma_u: float, sigma_epsilon: float
) -> dict[str, float]:
    """Compute analytical expected P&Ls for all agents.

    Parameters
    ----------
    sigma_v : float
        Fundamental value standard deviation.
    sigma_u : float
        Noise trader standard deviation.
    sigma_epsilon : float
        Privacy noise standard deviation.

    Returns
    -------
    dict
        Keys: pi_I (informed), pi_N (noise traders), pi_M (maker), zero_sum_check.
    """
    sc = _sigma_combined(sigma_u, sigma_epsilon)
    pi_I = 0.5 * sigma_v * sc
    pi_N = -(sigma_v * sigma_u**2) / (2.0 * sc)
    pi_M = -(sigma_v * sigma_epsilon**2) / (2.0 * sc)
    return {
        "pi_I": pi_I,
        "pi_N": pi_N,
        "pi_M": pi_M,
        "zero_sum_check": pi_I + pi_N + pi_M,
    }


def kyle_subsidy(sigma_v: float, sigma_u: float, sigma_epsilon: float) -> float:
    """Compute the privacy subsidy magnitude |pi_M|.

    Parameters
    ----------
    sigma_v, sigma_u, sigma_epsilon : float
        Model primitives.

    Returns
    -------
    float
        |pi_M| = sigma_v * sigma_epsilon^2 / (2 * sqrt(sigma_u^2 + sigma_epsilon^2)).
    """
    sc = _sigma_combined(sigma_u, sigma_epsilon)
    return (sigma_v * sigma_epsilon**2) / (2.0 * sc)


def kyle_first_derivative(
    sigma_v: float, sigma_u: float, sigma_epsilon: float
) -> float:
    """Compute d|pi_M|/d(sigma_epsilon).

    Formula:
        d|pi_M|/d_sigma_epsilon =
            sigma_v * sigma_epsilon * (2*sigma_u^2 + sigma_epsilon^2)
            / (2 * (sigma_u^2 + sigma_epsilon^2)^(3/2))

    Parameters
    ----------
    sigma_v, sigma_u, sigma_epsilon : float

    Returns
    -------
    float
        First derivative; strictly positive for sigma_epsilon > 0.
    """
    denom = (sigma_u**2 + sigma_epsilon**2) ** 1.5
    return sigma_v * sigma_epsilon * (2.0 * sigma_u**2 + sigma_epsilon**2) / (2.0 * denom)


def kyle_second_derivative(
    sigma_v: float, sigma_u: float, sigma_epsilon: float
) -> float:
    """Compute d^2|pi_M|/d(sigma_epsilon)^2.

    Formula:
        d^2|pi_M|/d_sigma_epsilon^2 =
            sigma_v * sigma_u^2 * (2*sigma_u^2 - sigma_epsilon^2)
            / (2 * (sigma_u^2 + sigma_epsilon^2)^(5/2))

    Sign flips at sigma_epsilon = sqrt(2) * sigma_u (inflection point).

    Parameters
    ----------
    sigma_v, sigma_u, sigma_epsilon : float

    Returns
    -------
    float
        Second derivative.
    """
    denom = (sigma_u**2 + sigma_epsilon**2) ** 2.5
    return sigma_v * sigma_u**2 * (2.0 * sigma_u**2 - sigma_epsilon**2) / (2.0 * denom)


def kyle_inflection_point(sigma_u: float) -> float:
    """Return the inflection point of |pi_M| w.r.t. sigma_epsilon.

    Parameters
    ----------
    sigma_u : float

    Returns
    -------
    float
        sqrt(2) * sigma_u.
    """
    return float(np.sqrt(2.0)) * sigma_u


def kyle_small_noise_asymptotic(
    sigma_v: float, sigma_u: float, sigma_epsilon: float
) -> float:
    """Leading-order small-noise approximation of |pi_M|.

    |pi_M| ~ (sigma_v / (2 * sigma_u)) * sigma_epsilon^2 + O(sigma_epsilon^4)

    Parameters
    ----------
    sigma_v, sigma_u, sigma_epsilon : float

    Returns
    -------
    float
        Leading-order quadratic approximation.
    """
    return (sigma_v / (2.0 * sigma_u)) * sigma_epsilon**2


def kyle_large_noise_asymptotic(sigma_v: float, sigma_epsilon: float) -> float:
    """Leading-order large-noise approximation of |pi_M|.

    |pi_M| ~ 0.5 * sigma_v * sigma_epsilon + O(sigma_epsilon^{-1})

    Parameters
    ----------
    sigma_v, sigma_epsilon : float

    Returns
    -------
    float
        Leading-order linear approximation.
    """
    return 0.5 * sigma_v * sigma_epsilon


def kyle_projection_coefficients(
    sigma_v: float, sigma_u: float, sigma_epsilon: float
) -> dict[str, float]:
    """Gaussian projection coefficients for E[v|y_tilde] and E[y|y_tilde].

    In the Kyle model, y_tilde = y + epsilon = beta_0*(v-p_0) + u + epsilon.
    Var(y_tilde) = beta_0^2 * sigma_v^2 + sigma_u^2 + sigma_epsilon^2
                 = (sigma_u^2 + sigma_epsilon^2) + sigma_u^2 + sigma_epsilon^2
                 Wait, let me be careful.

    beta_0 = sqrt(sigma_u^2 + sigma_epsilon^2) / sigma_v
    x = beta_0 * v  (centered at 0)
    y = x + u = beta_0*v + u
    y_tilde = y + epsilon = beta_0*v + u + epsilon

    Var(y_tilde) = beta_0^2*sigma_v^2 + sigma_u^2 + sigma_epsilon^2
                = (sigma_u^2 + sigma_epsilon^2) + sigma_u^2 + sigma_epsilon^2

    Cov(v, y_tilde) = beta_0 * sigma_v^2 = sigma_combined * sigma_v

    So E[v|y_tilde] = Cov(v, y_tilde)/Var(y_tilde) * y_tilde
                    = lambda_0 * y_tilde  (the pricing rule)

    For E[y|y_tilde]:
    Cov(y, y_tilde) = Var(y) = beta_0^2*sigma_v^2 + sigma_u^2 = (sigma_u^2 + sigma_epsilon^2) + sigma_u^2
    Wait, beta_0^2 * sigma_v^2 = (sigma_u^2 + sigma_epsilon^2).
    So Cov(y, y_tilde) = beta_0^2*sigma_v^2 + sigma_u^2 = sigma_u^2 + sigma_epsilon^2 + sigma_u^2.

    Hmm. Let me recompute:
    y = beta_0*v + u
    y_tilde = beta_0*v + u + epsilon

    Cov(y, y_tilde) = E[y * y_tilde] = E[(beta_0*v+u)(beta_0*v+u+epsilon)]
                   = beta_0^2*sigma_v^2 + sigma_u^2  (since epsilon is independent of y)
    Var(y_tilde) = beta_0^2*sigma_v^2 + sigma_u^2 + sigma_epsilon^2

    Let sc = sigma_combined = sqrt(sigma_u^2 + sigma_epsilon^2)
    beta_0 = sc/sigma_v, so beta_0^2*sigma_v^2 = sc^2 = sigma_u^2 + sigma_epsilon^2

    Cov(y, y_tilde) = sigma_u^2 + sigma_epsilon^2 + sigma_u^2 = 2*sigma_u^2 + sigma_epsilon^2
    Var(y_tilde) = sigma_u^2 + sigma_epsilon^2 + sigma_u^2 + sigma_epsilon^2 = 2*(sigma_u^2 + sigma_epsilon^2)

    E[y|y_tilde] = (2*sigma_u^2 + sigma_epsilon^2) / (2*(sigma_u^2 + sigma_epsilon^2)) * y_tilde

    Parameters
    ----------
    sigma_v, sigma_u, sigma_epsilon : float

    Returns
    -------
    dict
        Keys: coeff_Ev_given_ytilde (= lambda_0), coeff_Ey_given_ytilde,
              Var_ytilde, Cov_v_ytilde, Cov_y_ytilde.
    """
    sc = _sigma_combined(sigma_u, sigma_epsilon)
    lambda_0 = sigma_v / (2.0 * sc)
    beta_0 = sc / sigma_v

    var_ytilde = 2.0 * (sigma_u**2 + sigma_epsilon**2)
    cov_v_ytilde = beta_0 * sigma_v**2  # = sc * sigma_v... wait
    # Cov(v, y_tilde) = beta_0 * sigma_v^2 = (sc/sigma_v)*sigma_v^2 = sc*sigma_v
    cov_v_ytilde = sc * sigma_v
    cov_y_ytilde = 2.0 * sigma_u**2 + sigma_epsilon**2

    coeff_Ev = cov_v_ytilde / var_ytilde  # should equal lambda_0
    coeff_Ey = cov_y_ytilde / var_ytilde

    return {
        "lambda_0": lambda_0,
        "coeff_Ev_given_ytilde": coeff_Ev,
        "coeff_Ey_given_ytilde": coeff_Ey,
        "Var_ytilde": var_ytilde,
        "Cov_v_ytilde": cov_v_ytilde,
        "Cov_y_ytilde": cov_y_ytilde,
    }


def kyle_residual_covariance(
    sigma_v: float, sigma_u: float, sigma_epsilon: float
) -> float:
    """Compute -Cov(v - E[v|y_tilde], y - E[y|y_tilde]) analytically.

    This should equal pi_M (the maker's expected P&L).

    r_v = v - E[v|y_tilde]
    r_y = y - E[y|y_tilde]

    Cov(r_v, r_y) = Cov(v, y) - coeff_Ey * Cov(v, y_tilde)
                  - coeff_Ev * Cov(y_tilde, y) + coeff_Ev*coeff_Ey*Var(y_tilde)

    Cov(v, y) = beta_0 * sigma_v^2 = sc * sigma_v
    Var(y_tilde) = 2*(sigma_u^2 + sigma_epsilon^2)

    Parameters
    ----------
    sigma_v, sigma_u, sigma_epsilon : float

    Returns
    -------
    float
        -Cov(r_v, r_y); should equal pi_M.
    """
    sc = _sigma_combined(sigma_u, sigma_epsilon)
    proj = kyle_projection_coefficients(sigma_v, sigma_u, sigma_epsilon)
    coeff_Ev = proj["coeff_Ev_given_ytilde"]  # lambda_0
    coeff_Ey = proj["coeff_Ey_given_ytilde"]
    var_ytilde = proj["Var_ytilde"]
    cov_v_ytilde = proj["Cov_v_ytilde"]
    cov_y_ytilde = proj["Cov_y_ytilde"]

    # Cov(v, y) = beta_0 * sigma_v^2 = sc * sigma_v
    cov_v_y = sc * sigma_v

    # Cov(r_v, r_y) = Cov(v,y) - coeff_Ey*Cov(v,ytilde)
    #                - coeff_Ev*Cov(ytilde,y) + coeff_Ev*coeff_Ey*Var(ytilde)
    cov_rv_ry = (
        cov_v_y
        - coeff_Ey * cov_v_ytilde
        - coeff_Ev * cov_y_ytilde
        + coeff_Ev * coeff_Ey * var_ytilde
    )
    return -cov_rv_ry


def kyle_dimensionless_table(
    sigma_epsilon_values: list[float] | None = None,
) -> pd.DataFrame:
    """Generate the appendix dimensionless table for sigma_v = sigma_u = 1.

    Parameters
    ----------
    sigma_epsilon_values : list[float] | None
        Values of sigma_epsilon. If None, uses paper's canonical set.

    Returns
    -------
    pd.DataFrame
        Table with columns: sigma_epsilon, lambda, beta, subsidy.
    """
    if sigma_epsilon_values is None:
        sigma_epsilon_values = [0.0, 0.5, 1.0, float(np.sqrt(2)), 2.0, 3.0, 5.0]

    sigma_v, sigma_u = 1.0, 1.0
    rows = []
    for se in sigma_epsilon_values:
        eq = kyle_equilibrium(sigma_v, sigma_u, se)
        sub = kyle_subsidy(sigma_v, sigma_u, se)
        rows.append(
            {
                "sigma_epsilon": se,
                "lambda": round(eq["lambda_0"], 3),
                "beta": round(eq["beta_0"], 3),
                "subsidy": round(sub, 3),
            }
        )
    return pd.DataFrame(rows)


def kyle_btc_calibration(
    sigma_epsilon_ratios: list[float] | None = None,
    sigma_v: float = 3000.0,
    sigma_u: float = 1000.0,
    p_0: float = 60_000.0,
) -> pd.DataFrame:
    """BTC/USDT calibration table.

    Parameters
    ----------
    sigma_epsilon_ratios : list[float] | None
        Ratios sigma_epsilon/sigma_u. Default: {0.1, 0.5, 1, sqrt(2), 2}.
    sigma_v : float
        Fundamental value std dev in USD/BTC.
    sigma_u : float
        Noise trader std dev in BTC/day.
    p_0 : float
        Reference price in USD.

    Returns
    -------
    pd.DataFrame
        Table with sigma_epsilon_ratio, sigma_epsilon, lambda, beta, subsidy_usd,
        subsidy_normalized.
    """
    if sigma_epsilon_ratios is None:
        sigma_epsilon_ratios = [0.1, 0.5, 1.0, float(np.sqrt(2)), 2.0]

    rows = []
    for r in sigma_epsilon_ratios:
        se = r * sigma_u
        eq = kyle_equilibrium(sigma_v, sigma_u, se)
        sub = kyle_subsidy(sigma_v, sigma_u, se)
        rows.append(
            {
                "sigma_epsilon_ratio": r,
                "sigma_epsilon": se,
                "lambda_usd_per_btc": eq["lambda_0"],
                "beta_btc_per_usd": eq["beta_0"],
                "subsidy_usd_per_day": sub,
                "subsidy_normalized": sub / (sigma_v * sigma_u),
            }
        )
    return pd.DataFrame(rows)


def kyle_simulate(
    sigma_v: float,
    sigma_u: float,
    sigma_epsilon: float,
    p_0: float = 0.0,
    n_samples: int = 1_000_000,
    seed: int = 42,
) -> dict:
    """Monte Carlo simulation validation of the Kyle model.

    Parameters
    ----------
    sigma_v, sigma_u, sigma_epsilon : float
        Model primitives.
    p_0 : float
        Prior mean / reference price.
    n_samples : int
        Number of Monte Carlo draws.
    seed : int
        Random seed.

    Returns
    -------
    dict
        Sample P&Ls and analytical comparisons with confidence intervals.
    """
    eq = kyle_equilibrium(sigma_v, sigma_u, sigma_epsilon)
    pnls_analytical = kyle_pnls(sigma_v, sigma_u, sigma_epsilon)
    lambda_0 = eq["lambda_0"]
    beta_0 = eq["beta_0"]

    rng = np.random.default_rng(seed)
    v = rng.normal(p_0, sigma_v, n_samples)
    u = rng.normal(0.0, sigma_u, n_samples)
    epsilon = rng.normal(0.0, sigma_epsilon, n_samples)

    x = beta_0 * (v - p_0)        # informed order
    y = x + u                      # true settled flow
    y_tilde = y + epsilon          # observed privacy-noised signal
    p = p_0 + lambda_0 * y_tilde   # executed price

    # P&L realization: maker settles on true flow y
    pnl_I_sample = np.mean((v - p) * x)
    pnl_N_sample = np.mean((v - p) * u)
    pnl_M_sample = np.mean((p - v) * y)

    std_M = np.std((p - v) * y, ddof=1) / np.sqrt(n_samples)

    return {
        "sample_pi_I": pnl_I_sample,
        "sample_pi_N": pnl_N_sample,
        "sample_pi_M": pnl_M_sample,
        "analytical_pi_I": pnls_analytical["pi_I"],
        "analytical_pi_N": pnls_analytical["pi_N"],
        "analytical_pi_M": pnls_analytical["pi_M"],
        "abs_error_pi_M": abs(pnl_M_sample - pnls_analytical["pi_M"]),
        "std_error_pi_M": std_M,
        "zero_sum_sample": pnl_I_sample + pnl_N_sample + pnl_M_sample,
        "n_samples": n_samples,
    }
