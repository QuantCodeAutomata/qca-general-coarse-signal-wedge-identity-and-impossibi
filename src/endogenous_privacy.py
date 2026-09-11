"""
Exp 6: Endogenous Privacy Choice, Differential-Privacy Benefit Tradeoff,
and Elasticity Amplification.

Reproduces leading-order welfare objective with interior optimum:
    W(sigma_epsilon) = -bc/sigma_epsilon - A*sigma_epsilon^4

Optimal privacy:
    sigma_epsilon* = (bc / (4A))^(1/5)

Elasticities of sigma_epsilon* w.r.t. primitives:
    b: 1/5,  kappa: -1/5,  sigma_u: 3/5,  sigma_v: -2/5,  Delta_DP: 1/5

Elasticity amplification for price impact:
    d ln lambda* / d ln sigma_v = (5 + 7*theta) / (5*(1+theta))
    where theta = (sigma_epsilon*)^2 / sigma_u^2
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def dp_constant(Delta_DP: float, delta: float) -> float:
    """Compute Gaussian mechanism DP constant c.

    c = Delta_DP * sqrt(2 * ln(1.25 / delta))

    Parameters
    ----------
    Delta_DP : float
        Global sensitivity.
    delta : float
        DP failure probability in (0, 1).

    Returns
    -------
    float
        Constant c relating sigma_epsilon to epsilon_DP via epsilon_DP = c/sigma_epsilon.
    """
    assert Delta_DP > 0, "Delta_DP must be positive"
    assert 0 < delta < 1, "delta must be in (0, 1)"
    return Delta_DP * np.sqrt(2.0 * np.log(1.25 / delta))


def deadweight_coefficient(
    kappa: float, sigma_v: float, sigma_u: float
) -> float:
    """Leading-order deadweight loss coefficient A.

    A = sqrt(2*pi) * kappa * sigma_v^2 / (64 * sigma_u^3)

    Parameters
    ----------
    kappa : float
        Liquidity semi-elasticity.
    sigma_v, sigma_u : float

    Returns
    -------
    float
        Coefficient A in the quartic DWL term.
    """
    return np.sqrt(2.0 * np.pi) * kappa * sigma_v**2 / (64.0 * sigma_u**3)


def privacy_benefit(sigma_epsilon: float, b: float, c: float) -> float:
    """Privacy benefit function B(sigma_epsilon).

    B = -b * c / sigma_epsilon  (monotone decreasing in sigma_epsilon,
    i.e., lower sigma_epsilon = stronger privacy = more benefit)

    Parameters
    ----------
    sigma_epsilon : float
        Privacy noise standard deviation.
    b : float
        Weight on privacy benefit.
    c : float
        DP constant from dp_constant().

    Returns
    -------
    float
    """
    assert sigma_epsilon > 0, "sigma_epsilon must be positive"
    return -b * c / sigma_epsilon


def welfare_objective(
    sigma_epsilon: float, b: float, c: float, A: float
) -> float:
    """Leading-order welfare objective W(sigma_epsilon).

    W = -bc/sigma_epsilon - A*sigma_epsilon^4

    Parameters
    ----------
    sigma_epsilon : float
    b, c, A : float

    Returns
    -------
    float
    """
    assert sigma_epsilon > 0
    return -b * c / sigma_epsilon - A * sigma_epsilon**4


def optimal_sigma_epsilon(b: float, c: float, A: float) -> float:
    """Closed-form interior optimum sigma_epsilon*.

    Derived from FOC: bc/sigma_epsilon^2 = 4A*sigma_epsilon^3
    => sigma_epsilon* = (bc / (4A))^(1/5)

    Parameters
    ----------
    b, c, A : float
        b > 0, c > 0, A > 0.

    Returns
    -------
    float
        Interior optimal privacy scale.
    """
    assert b > 0 and c > 0 and A > 0, "b, c, A must be positive"
    return (b * c / (4.0 * A)) ** 0.2


def optimal_sigma_epsilon_primitives(
    b: float,
    Delta_DP: float,
    delta: float,
    kappa: float,
    sigma_v: float,
    sigma_u: float,
) -> float:
    """Closed-form sigma_epsilon* in primitive parameters.

    sigma_epsilon* = [2^(4/5) * Delta_DP^(1/5) * b^(1/5) * sigma_u^(3/5)
                      * (ln(5/(4*delta)))^(1/10)]
                     / [pi^(1/10) * kappa^(1/5) * sigma_v^(2/5)]

    Note: ln(1.25/delta) = ln(5/(4*delta)), consistent with c^2 = 2*Delta_DP^2*ln(1.25/delta).

    Parameters
    ----------
    b, Delta_DP, delta, kappa, sigma_v, sigma_u : float

    Returns
    -------
    float
    """
    c = dp_constant(Delta_DP, delta)
    A = deadweight_coefficient(kappa, sigma_v, sigma_u)
    return optimal_sigma_epsilon(b, c, A)


def verify_foc(
    sigma_star: float, b: float, c: float, A: float, atol: float = 1e-12
) -> bool:
    """Verify the first-order condition bc/sigma_star^2 = 4A*sigma_star^3.

    Parameters
    ----------
    sigma_star : float
    b, c, A : float
    atol : float

    Returns
    -------
    bool
    """
    lhs = b * c / sigma_star**2
    rhs = 4.0 * A * sigma_star**3
    return abs(lhs - rhs) < atol


def sigma_star_elasticities(b: float, c: float, A: float) -> dict[str, float]:
    """Compute elasticities of sigma_epsilon* w.r.t. each parameter.

    From sigma_epsilon* = (bc/(4A))^(1/5):
        d ln sigma_epsilon* / d ln b       = 1/5
        d ln sigma_epsilon* / d ln c       = 1/5
        d ln sigma_epsilon* / d ln A       = -1/5
        d ln sigma_epsilon* / d ln kappa   = -1/5  (A proportional to kappa)
        d ln sigma_epsilon* / d ln sigma_u = 3/5   (A proportional to sigma_u^{-3})
        d ln sigma_epsilon* / d ln sigma_v = -2/5  (A proportional to sigma_v^2)
        d ln sigma_epsilon* / d ln Delta_DP = 1/5  (c proportional to Delta_DP)

    For delta, d ln sigma_epsilon* / d ln delta:
        c^2 = 2*Delta_DP^2*ln(1.25/delta)
        d ln c / d ln delta = -1 / (2 * ln(1.25/delta))
        d ln sigma_epsilon* / d ln delta = (1/5) * d ln c / d ln delta
                                         = -1 / (10 * ln(1.25/delta))

    Parameters
    ----------
    b, c, A : float

    Returns
    -------
    dict
    """
    return {
        "e_b": 1.0 / 5.0,
        "e_c": 1.0 / 5.0,
        "e_A": -1.0 / 5.0,
        "e_kappa": -1.0 / 5.0,
        "e_sigma_u": 3.0 / 5.0,
        "e_sigma_v": -2.0 / 5.0,
        "e_Delta_DP": 1.0 / 5.0,
    }


def delta_elasticity(delta: float) -> float:
    """Elasticity of sigma_epsilon* w.r.t. delta.

    d ln sigma_epsilon* / d ln delta = -1 / (10 * ln(5/(4*delta)))

    Parameters
    ----------
    delta : float

    Returns
    -------
    float
    """
    return -1.0 / (10.0 * np.log(1.25 / delta))


def theta_ratio(sigma_epsilon_star: float, sigma_u: float) -> float:
    """Compute theta = (sigma_epsilon*)^2 / sigma_u^2.

    Parameters
    ----------
    sigma_epsilon_star : float
    sigma_u : float

    Returns
    -------
    float
    """
    return (sigma_epsilon_star / sigma_u) ** 2


def lambda_elasticity_amplification(theta: float) -> float:
    """Endogenous price-impact elasticity amplification.

    d ln lambda* / d ln sigma_v = (5 + 7*theta) / (5*(1 + theta))

    Range: (1, 7/5) for theta in (0, infinity).
    At theta->0: approaches 1.
    At theta->infinity: approaches 7/5.

    Parameters
    ----------
    theta : float
        Ratio (sigma_epsilon*)^2 / sigma_u^2.

    Returns
    -------
    float
    """
    return (5.0 + 7.0 * theta) / (5.0 * (1.0 + theta))


def beta_elasticity_amplification(theta: float) -> float:
    """Endogenous trading intensity elasticity amplification.

    d ln beta* / d ln sigma_v = -(5 + 7*theta) / (5*(1 + theta))

    Parameters
    ----------
    theta : float

    Returns
    -------
    float
    """
    return -(5.0 + 7.0 * theta) / (5.0 * (1.0 + theta))


def check_high_privacy_regime(
    sigma_epsilon_star: float, c: float
) -> dict[str, bool | float]:
    """Check whether high-privacy regime assumption holds: sigma_epsilon* > c.

    Parameters
    ----------
    sigma_epsilon_star : float
    c : float
        DP constant.

    Returns
    -------
    dict
        Keys: high_privacy_holds (bool), sigma_epsilon_star, c, ratio.
    """
    return {
        "high_privacy_holds": bool(sigma_epsilon_star > c),
        "sigma_epsilon_star": sigma_epsilon_star,
        "c": c,
        "ratio": sigma_epsilon_star / c if c > 0 else float("inf"),
    }


def check_interiority(
    b: float,
    c: float,
    kappa: float,
    sigma_u: float,
    sigma_v: float,
) -> dict[str, bool | float]:
    """Check exact-deadweight interiority: bc < sqrt(2*pi)*kappa*sigma_u^2*sigma_v^2/8.

    Parameters
    ----------
    b, c, kappa, sigma_u, sigma_v : float

    Returns
    -------
    dict
        Keys: interior_condition_holds, lhs, rhs, margin.
    """
    lhs = b * c
    rhs = np.sqrt(2.0 * np.pi) * kappa * sigma_u**2 * sigma_v**2 / 8.0
    return {
        "interior_condition_holds": bool(lhs < rhs),
        "lhs": lhs,
        "rhs": rhs,
        "margin": rhs - lhs,
    }


def welfare_grid(
    sigma_epsilon_grid: np.ndarray,
    b: float,
    c: float,
    A: float,
) -> np.ndarray:
    """Evaluate welfare objective W on a grid of sigma_epsilon values.

    Parameters
    ----------
    sigma_epsilon_grid : np.ndarray
        Positive values of sigma_epsilon.
    b, c, A : float

    Returns
    -------
    np.ndarray
        W(sigma_epsilon) values.
    """
    return np.array([welfare_objective(se, b, c, A) for se in sigma_epsilon_grid])
