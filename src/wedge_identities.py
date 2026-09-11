"""
Exp 1: General Coarse-Signal Wedge Identity and Impossibility Result.

This module verifies model-agnostic analytical results showing that when a market
maker settles on true order flow y but prices on a coarsened signal S, expected
maker P&L equals an executed-price wedge.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray


def compute_pnl(v: NDArray, y: NDArray, Q: NDArray) -> float:
    """Compute direct maker expected P&L: Pi_M = E[(Q - v) * y].

    Parameters
    ----------
    v : NDArray
        Realized fundamental values.
    y : NDArray
        Realized true settled signed order flow.
    Q : NDArray
        Executed prices (measurable w.r.t. coarse signal S).

    Returns
    -------
    float
        Sample estimate of E[(Q - v) * y].
    """
    return float(np.mean((Q - v) * y))


def wedge_general(v: NDArray, y: NDArray, Q: NDArray) -> float:
    """Compute general wedge decomposition: -Cov(v - Q, y) - E[v - Q] * E[y].

    This equals the direct maker P&L Pi_M = E[(Q - v) * y] by identity.

    Parameters
    ----------
    v : NDArray
        Realized fundamental values.
    y : NDArray
        Realized true settled signed order flow.
    Q : NDArray
        Executed prices.

    Returns
    -------
    float
        Sample estimate of -Cov(v - Q, y) - E[v - Q] * E[y].
    """
    residual = v - Q
    # ddof=0 (population covariance) so the algebraic identity holds exactly:
    # E[(Q-v)y] = -Cov(v-Q,y)[ddof=0] - E[v-Q]·E[y]
    cov_term = -float(np.cov(residual, y, ddof=0)[0, 1])
    mean_term = -float(np.mean(residual)) * float(np.mean(y))
    return cov_term + mean_term


def wedge_single_price(
    v: NDArray,
    y: NDArray,
    Ev_given_S: NDArray,
    Ey_given_S: NDArray,
) -> float:
    """Compute reduced covariance wedge in single-price efficient-pricing case.

    When Q = E[v|S], compute -Cov(r_v, r_y) where:
        r_v = v - E[v|S]
        r_y = y - E[y|S]

    NOTE: This formula is valid ONLY when Q is a single conditional expectation
    (e.g., Kyle model). It is NOT valid in side-dependent quote models such as
    Glosten-Milgrom.

    Parameters
    ----------
    v : NDArray
        Realized fundamental values.
    y : NDArray
        Realized true settled signed order flow.
    Ev_given_S : NDArray
        Conditional expectation E[v|S] (i.e., Q = E[v|S]).
    Ey_given_S : NDArray
        Conditional expectation E[y|S].

    Returns
    -------
    float
        Sample estimate of -Cov(v - E[v|S], y - E[y|S]).
    """
    r_v = v - Ev_given_S
    r_y = y - Ey_given_S
    # ddof=0 (population covariance) for consistency with the wedge identity
    return -float(np.cov(r_v, r_y, ddof=0)[0, 1])


def strict_coarsening_metric(y: NDArray, Ey_given_S: NDArray) -> float:
    """Compute the strict coarsening diagnostic: Var(y - E[y|S]).

    If this variance > 0, the signal S is strictly coarser than y.
    If it equals 0, the signal is effectively non-coarsened relative to y.

    Parameters
    ----------
    y : NDArray
        Realized true settled signed order flow.
    Ey_given_S : NDArray
        Conditional expectation E[y|S].

    Returns
    -------
    float
        Sample variance of y - E[y|S].
    """
    return float(np.var(y - Ey_given_S, ddof=1))


def verify_identities(
    v: NDArray,
    y: NDArray,
    Q: NDArray,
    Ev_given_S: NDArray | None = None,
    Ey_given_S: NDArray | None = None,
    atol: float = 1e-6,
) -> dict:
    """Verify wedge identities on sample arrays and return a structured report.

    Checks:
    (a) Direct P&L matches general wedge decomposition.
    (b) Reduced covariance form matches (if single-price case with centered means).
    (c) Strict coarsening criterion.

    Parameters
    ----------
    v : NDArray
        Realized fundamental values.
    y : NDArray
        Realized true settled signed order flow.
    Q : NDArray
        Executed prices.
    Ev_given_S : NDArray | None
        Conditional mean E[v|S] for single-price reduced form check.
    Ey_given_S : NDArray | None
        Conditional mean E[y|S] for single-price reduced form check.
    atol : float
        Absolute tolerance for numerical match (default 1e-6 for Monte Carlo).

    Returns
    -------
    dict
        Dictionary with keys: direct_pnl, wedge_general, wedge_single_price,
        strict_coarsening_variance, abs_error_general, abs_error_single,
        pass_general, pass_single, subsidy_sign_correct.
    """
    direct = compute_pnl(v, y, Q)
    general = wedge_general(v, y, Q)
    abs_err_general = abs(direct - general)
    pass_general = abs_err_general < atol

    result: dict = {
        "direct_pnl": direct,
        "wedge_general": general,
        "abs_error_general": abs_err_general,
        "pass_general": pass_general,
        "wedge_single_price": None,
        "abs_error_single": None,
        "pass_single": None,
        "strict_coarsening_variance": None,
        "subsidy_sign_correct": direct <= atol,
    }

    if Ev_given_S is not None and Ey_given_S is not None:
        single = wedge_single_price(v, y, Ev_given_S, Ey_given_S)
        scm = strict_coarsening_metric(y, Ey_given_S)
        abs_err_single = abs(direct - single)
        pass_single = abs_err_single < atol

        result["wedge_single_price"] = single
        result["abs_error_single"] = abs_err_single
        result["pass_single"] = pass_single
        result["strict_coarsening_variance"] = scm
        result["subsidy_sign_correct"] = direct <= atol

    return result


def simulate_gaussian_example(
    n_samples: int = 1_000_000,
    rng_seed: int = 42,
    sigma_v: float = 1.0,
    sigma_u: float = 0.5,
    sigma_epsilon: float = 0.5,
) -> tuple[NDArray, NDArray, NDArray, NDArray, NDArray, NDArray]:
    """Generate synthetic Gaussian draws for wedge identity validation.

    Model:
        v ~ N(0, sigma_v^2)
        u ~ N(0, sigma_u^2)
        epsilon ~ N(0, sigma_epsilon^2)

    Kyle-style equilibrium:
        sigma_combined = sqrt(sigma_u^2 + sigma_epsilon^2)
        lambda_0 = sigma_v / (2 * sigma_combined)
        beta_0 = sigma_combined / sigma_v
        x = beta_0 * v         (informed order, centered at p_0=0)
        y = x + u              (true settled flow)
        S = y + epsilon        (coarse signal observed by maker, y_tilde)
        Q = E[v|S] = lambda_0 * S (Gaussian projection, single-price efficient pricing)
        E[y|S] = (sigma_u^2 + beta_0*sigma_v^2) / (sigma_u^2 + sigma_epsilon^2 + sigma_v^2*beta_0^2) * S

    Parameters
    ----------
    n_samples : int
        Number of Monte Carlo draws.
    rng_seed : int
        Random seed for reproducibility.
    sigma_v, sigma_u, sigma_epsilon : float
        Model primitives.

    Returns
    -------
    tuple
        (v, y, S, Q, Ev_given_S, Ey_given_S) as NDArrays.
    """
    rng = np.random.default_rng(rng_seed)

    sigma_combined = np.sqrt(sigma_u**2 + sigma_epsilon**2)
    lambda_0 = sigma_v / (2.0 * sigma_combined)
    beta_0 = sigma_combined / sigma_v

    v = rng.normal(0.0, sigma_v, n_samples)
    u = rng.normal(0.0, sigma_u, n_samples)
    epsilon = rng.normal(0.0, sigma_epsilon, n_samples)

    x = beta_0 * v
    y = x + u
    S = y + epsilon  # y_tilde

    # Q = E[v|S] = lambda_0 * S  (Gaussian projection; single-price efficient pricing)
    Ev_given_S = lambda_0 * S  # same as Q

    # E[y|S] by Gaussian projection: Cov(y, S) / Var(S)
    # Cov(y, S) = Cov(y, y + epsilon) = Var(y) = (beta_0*sigma_v)^2 + sigma_u^2
    var_y = (beta_0 * sigma_v) ** 2 + sigma_u**2
    var_S = var_y + sigma_epsilon**2
    Ey_given_S = (var_y / var_S) * S

    Q = Ev_given_S  # single-price efficient pricing

    return v, y, S, Q, Ev_given_S, Ey_given_S


def simulate_no_coarsening_example(
    n_samples: int = 500_000,
    rng_seed: int = 0,
    sigma_v: float = 1.0,
    sigma_u: float = 0.5,
) -> tuple[NDArray, NDArray, NDArray, NDArray, NDArray, NDArray]:
    """Generate no-coarsening example where S = y exactly.

    Parameters
    ----------
    n_samples : int
        Number of Monte Carlo draws.
    rng_seed : int
        Random seed.
    sigma_v, sigma_u : float
        Model primitives (sigma_epsilon = 0).

    Returns
    -------
    tuple
        (v, y, S, Q, Ev_given_S, Ey_given_S) where Var(y - E[y|S]) ~ 0.
    """
    return simulate_gaussian_example(
        n_samples=n_samples,
        rng_seed=rng_seed,
        sigma_v=sigma_v,
        sigma_u=sigma_u,
        sigma_epsilon=1e-12,  # effectively zero
    )


def build_verification_table(cases: list[dict]) -> pd.DataFrame:
    """Build a summary table from multiple verification case results.

    Parameters
    ----------
    cases : list[dict]
        List of dicts from verify_identities(), each with optional 'case_id'.

    Returns
    -------
    pd.DataFrame
        Table with columns: case_id, direct_pnl, wedge_general, wedge_single_price,
        strict_coarsening_variance, abs_error_general, pass_general, pass_single.
    """
    rows = []
    for i, c in enumerate(cases):
        rows.append(
            {
                "case_id": c.get("case_id", i),
                "direct_pnl": c.get("direct_pnl"),
                "wedge_general": c.get("wedge_general"),
                "wedge_single_price": c.get("wedge_single_price"),
                "strict_coarsening_variance": c.get("strict_coarsening_variance"),
                "abs_error_general": c.get("abs_error_general"),
                "abs_error_single": c.get("abs_error_single"),
                "pass_general": c.get("pass_general"),
                "pass_single": c.get("pass_single"),
                "subsidy_sign_correct": c.get("subsidy_sign_correct"),
            }
        )
    return pd.DataFrame(rows)
