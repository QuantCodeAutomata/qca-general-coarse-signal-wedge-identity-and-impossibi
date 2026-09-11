"""
Exp 4: Continuous-Time Kyle-Back Model with Brownian Privacy Noise.

Reproduces the continuous-time equilibrium when the market maker prices on
privacy-noised cumulative order flow but settles on true flow.

Key equilibrium objects:
    lambda(t) = sigma_v / sqrt(sigma_u^2 + sigma_epsilon^2)  [constant]
    beta(t)   = sqrt(sigma_u^2 + sigma_epsilon^2) / (sigma_v * (1 - t))
    Sigma(t)  = sigma_v^2 * (1 - t)

Cumulative P&Ls:
    Pi_I = sigma_v * sqrt(sigma_u^2 + sigma_epsilon^2)
    Pi_N = -(sigma_v * sigma_u^2) / sqrt(sigma_u^2 + sigma_epsilon^2)
    Pi_M = -(sigma_v * sigma_epsilon^2) / sqrt(sigma_u^2 + sigma_epsilon^2)

Key relation: |Pi_M(T=1)| = 2 * |pi_M| (single-period)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray


def ct_kyle_lambda(
    sigma_v: float, sigma_u: float, sigma_epsilon: float
) -> float:
    """Constant price impact coefficient lambda in the CT Kyle-Back model.

    Parameters
    ----------
    sigma_v : float
        Fundamental value std dev.
    sigma_u : float
        Noise trader Brownian std dev.
    sigma_epsilon : float
        Privacy noise Brownian std dev.

    Returns
    -------
    float
        lambda = sigma_v / sqrt(sigma_u^2 + sigma_epsilon^2).
    """
    assert sigma_v > 0 and sigma_u > 0, "sigma_v, sigma_u must be positive"
    assert sigma_epsilon >= 0, "sigma_epsilon must be non-negative"
    return sigma_v / np.sqrt(sigma_u**2 + sigma_epsilon**2)


def ct_kyle_beta(
    t: float | NDArray,
    sigma_v: float,
    sigma_u: float,
    sigma_epsilon: float,
) -> float | NDArray:
    """Time-varying informed trading intensity beta(t).

    Parameters
    ----------
    t : float | NDArray
        Time in [0, 1). Must not equal 1 (singularity).
    sigma_v, sigma_u, sigma_epsilon : float

    Returns
    -------
    float | NDArray
        beta(t) = sqrt(sigma_u^2 + sigma_epsilon^2) / (sigma_v * (1 - t)).
    """
    sc = np.sqrt(sigma_u**2 + sigma_epsilon**2)
    return sc / (sigma_v * (1.0 - t))


def ct_kyle_sigma(t: float | NDArray, sigma_v: float) -> float | NDArray:
    """Posterior variance path Sigma(t) = sigma_v^2 * (1 - t).

    Parameters
    ----------
    t : float | NDArray
        Time in [0, 1].
    sigma_v : float

    Returns
    -------
    float | NDArray
        Posterior variance at time t.
    """
    return sigma_v**2 * (1.0 - t)


def ct_kyle_equilibrium(
    sigma_v: float, sigma_u: float, sigma_epsilon: float
) -> dict:
    """Summarize the continuous-time Kyle-Back equilibrium.

    Parameters
    ----------
    sigma_v, sigma_u, sigma_epsilon : float

    Returns
    -------
    dict
        Keys: lambda (constant), Sigma_0, Sigma_1, description of beta(t) and Sigma(t).
    """
    lam = ct_kyle_lambda(sigma_v, sigma_u, sigma_epsilon)
    return {
        "lambda": lam,
        "Sigma_0": sigma_v**2,
        "Sigma_1": 0.0,
        "beta_formula": "sqrt(sigma_u^2+sigma_epsilon^2) / (sigma_v*(1-t))",
        "Sigma_formula": "sigma_v^2 * (1-t)",
        "sigma_v": sigma_v,
        "sigma_u": sigma_u,
        "sigma_epsilon": sigma_epsilon,
    }


def ct_kyle_pnls(
    sigma_v: float, sigma_u: float, sigma_epsilon: float
) -> dict[str, float]:
    """Compute cumulative expected P&Ls in the CT Kyle-Back model.

    Parameters
    ----------
    sigma_v, sigma_u, sigma_epsilon : float

    Returns
    -------
    dict
        Keys: Pi_I, Pi_N, Pi_M, zero_sum_check.
    """
    sc = np.sqrt(sigma_u**2 + sigma_epsilon**2)
    Pi_I = sigma_v * sc
    Pi_N = -(sigma_v * sigma_u**2) / sc
    Pi_M = -(sigma_v * sigma_epsilon**2) / sc
    return {
        "Pi_I": Pi_I,
        "Pi_N": Pi_N,
        "Pi_M": Pi_M,
        "zero_sum_check": Pi_I + Pi_N + Pi_M,
    }


def ct_kyle_wedge_rate(
    sigma_v: float, sigma_u: float, sigma_epsilon: float
) -> float:
    """Instantaneous wedge rate: E[(p_t - v) dy_t] = -lambda * sigma_epsilon^2 dt.

    Integrating over [0,1] gives cumulative subsidy |Pi_M|.

    Parameters
    ----------
    sigma_v, sigma_u, sigma_epsilon : float

    Returns
    -------
    float
        -lambda * sigma_epsilon^2 (rate per unit time).
    """
    lam = ct_kyle_lambda(sigma_v, sigma_u, sigma_epsilon)
    return -lam * sigma_epsilon**2


def ct_kyle_horizon_scaling(
    T: float, sigma_v: float, sigma_u: float, sigma_epsilon: float
) -> float:
    """Generic horizon-T cumulative subsidy.

    |Pi_M(T)| = sqrt(T) * sigma_v * sigma_epsilon^2 / sqrt(sigma_u^2 + sigma_epsilon^2)

    Parameters
    ----------
    T : float
        Horizon.
    sigma_v, sigma_u, sigma_epsilon : float

    Returns
    -------
    float
        Cumulative subsidy magnitude.
    """
    sc = np.sqrt(sigma_u**2 + sigma_epsilon**2)
    return np.sqrt(T) * sigma_v * sigma_epsilon**2 / sc


def ct_vs_single_period_ratio(
    sigma_v: float, sigma_u: float, sigma_epsilon: float
) -> float:
    """Ratio |Pi_M| / |pi_M| between CT (T=1) and single-period models.

    Should equal exactly 2 at T=1 for any sigma_v, sigma_u, sigma_epsilon.

    Parameters
    ----------
    sigma_v, sigma_u, sigma_epsilon : float

    Returns
    -------
    float
        Ratio; expected value = 2.0.
    """
    from src.kyle_model import kyle_subsidy

    Pi_M_abs = abs(ct_kyle_pnls(sigma_v, sigma_u, sigma_epsilon)["Pi_M"])
    pi_M_abs = kyle_subsidy(sigma_v, sigma_u, sigma_epsilon)
    if pi_M_abs == 0:
        return float("nan")
    return Pi_M_abs / pi_M_abs


def ct_kyle_simulate(
    sigma_v: float,
    sigma_u: float,
    sigma_epsilon: float,
    p_0: float = 0.0,
    n_steps: int = 1000,
    n_paths: int = 5000,
    seed: int = 42,
) -> dict:
    """Simulate continuous-time paths via Euler discretization with grid refinement.

    Uses a nonuniform grid t_i = 1 - (1 - i/N)^a with a=2 to cluster near t=1,
    avoids the terminal singularity by stopping at 1 - eps.

    Parameters
    ----------
    sigma_v, sigma_u, sigma_epsilon : float
    p_0 : float
    n_steps : int
        Number of time steps (excluding terminal point).
    n_paths : int
        Number of Monte Carlo paths.
    seed : int

    Returns
    -------
    dict
        Sample mean P&Ls, analytical P&Ls, and comparison statistics.
    """
    analytical = ct_kyle_pnls(sigma_v, sigma_u, sigma_epsilon)
    lam = ct_kyle_lambda(sigma_v, sigma_u, sigma_epsilon)

    rng = np.random.default_rng(seed)
    eps_terminal = 1e-4  # stop before t=1

    # Nonuniform grid clustered near t=1
    a = 2.0
    i_vals = np.arange(1, n_steps + 1)
    t_grid = 1.0 - (1.0 - (i_vals / n_steps)) ** a
    t_grid[-1] = min(t_grid[-1], 1.0 - eps_terminal)
    t_grid = np.sort(t_grid)
    dt = np.diff(np.concatenate([[0.0], t_grid]))  # shape (n_steps,)

    # Analytical Beta(t) and Lambda
    sc = np.sqrt(sigma_u**2 + sigma_epsilon**2)

    # Draw v for each path
    v = rng.normal(p_0, sigma_v, n_paths)  # (n_paths,)

    # Initialize
    p = np.full(n_paths, p_0, dtype=float)
    Pi_I_path = np.zeros(n_paths)
    Pi_N_path = np.zeros(n_paths)
    Pi_M_path = np.zeros(n_paths)

    for k, t_k in enumerate(t_grid):
        dt_k = dt[k]
        beta_k = sc / (sigma_v * (1.0 - t_k + eps_terminal))

        # Brownian increments
        dW_u = rng.normal(0.0, np.sqrt(dt_k), n_paths)
        dW_eps = rng.normal(0.0, np.sqrt(dt_k), n_paths)

        # Informed order increment
        dx = beta_k * (v - p) * dt_k
        du = sigma_u * dW_u
        dy = dx + du
        d_eps = sigma_epsilon * dW_eps
        dy_tilde = dy + d_eps

        # Price update (post-update pricing)
        dp = lam * dy_tilde
        p_new = p + dp

        # Accumulate P&Ls
        Pi_I_path += (v - p) * dx
        Pi_N_path += (v - p) * du
        Pi_M_path += (p - v) * dy  # maker settles on true flow dy

        p = p_new

    return {
        "sample_Pi_I": float(np.mean(Pi_I_path)),
        "sample_Pi_N": float(np.mean(Pi_N_path)),
        "sample_Pi_M": float(np.mean(Pi_M_path)),
        "analytical_Pi_I": analytical["Pi_I"],
        "analytical_Pi_N": analytical["Pi_N"],
        "analytical_Pi_M": analytical["Pi_M"],
        "abs_error_Pi_M": abs(float(np.mean(Pi_M_path)) - analytical["Pi_M"]),
        "zero_sum_sample": float(np.mean(Pi_I_path + Pi_N_path + Pi_M_path)),
        "n_paths": n_paths,
        "n_steps": n_steps,
    }


def ct_sigma_path(
    t_grid: NDArray,
    sigma_v: float,
) -> NDArray:
    """Evaluate posterior variance path Sigma(t) on a time grid.

    Parameters
    ----------
    t_grid : NDArray
        Array of times in [0, 1].
    sigma_v : float

    Returns
    -------
    NDArray
        Sigma(t) values.
    """
    return ct_kyle_sigma(t_grid, sigma_v)


def ct_time_varying_privacy(
    avg_sigma_epsilon_sq: float,
    sigma_v: float,
    sigma_u: float,
) -> float:
    """Cumulative subsidy with time-varying privacy noise.

    If sigma_epsilon(t)^2 varies with time, replace sigma_epsilon^2 with
    <sigma_epsilon^2> = integral_0^1 sigma_epsilon(t)^2 dt.

    |Pi_M| = sigma_v * <sigma_epsilon^2> / sqrt(sigma_u^2 + <sigma_epsilon^2>)

    Parameters
    ----------
    avg_sigma_epsilon_sq : float
        Time-averaged privacy variance.
    sigma_v, sigma_u : float

    Returns
    -------
    float
        Cumulative subsidy magnitude.
    """
    denom = np.sqrt(sigma_u**2 + avg_sigma_epsilon_sq)
    return sigma_v * avg_sigma_epsilon_sq / denom
