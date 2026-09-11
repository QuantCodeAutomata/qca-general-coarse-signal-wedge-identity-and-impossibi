"""
Exp 3: Glosten-Milgrom Model with Binary Direction-Flipping Privacy Channel.

Reproduces single-round GM model under a binary-symmetric channel that flips
the observed direction signal with probability eta. Verifies exact quotes,
spread compression, P&Ls, weighted zero-sum accounting, and executed-price wedge.

Key formulas:
    s = mu * (1 - 2*eta)
    ask = midpoint + s * Delta / 2
    bid = midpoint - s * Delta / 2
    spread = mu * (1 - 2*eta) * Delta
    pi_I = ((1 - mu*(1-2*eta)) / 2) * Delta
    pi_N = -(mu*(1-2*eta) / 2) * Delta
    pi_M = -mu * eta * Delta
    Weighted zero-sum: mu * pi_I + (1-mu) * pi_N + pi_M = 0
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def gm_quotes(
    v_H: float, v_L: float, mu: float, eta: float
) -> tuple[float, float, float]:
    """Compute ask, bid, and spread in the GM model with binary privacy channel.

    Parameters
    ----------
    v_H : float
        High fundamental value.
    v_L : float
        Low fundamental value (v_H > v_L).
    mu : float
        Informed trader arrival probability in (0, 1).
    eta : float
        Direction flip probability in [0, 0.5].

    Returns
    -------
    tuple[float, float, float]
        (ask, bid, spread).
    """
    assert v_H > v_L, "v_H must exceed v_L"
    assert 0 < mu < 1, "mu must be in (0, 1)"
    assert 0 <= eta <= 0.5, "eta must be in [0, 0.5]"

    Delta = v_H - v_L
    midpoint = (v_H + v_L) / 2.0
    s = mu * (1.0 - 2.0 * eta)
    ask = midpoint + s * Delta / 2.0
    bid = midpoint - s * Delta / 2.0
    spread = ask - bid
    return ask, bid, spread


def gm_exact_pnls(
    v_H: float, v_L: float, mu: float, eta: float
) -> dict[str, float]:
    """Compute exact expected P&Ls using closed-form formulas.

    Parameters
    ----------
    v_H, v_L : float
        Fundamental values.
    mu : float
        Informed arrival probability.
    eta : float
        Direction flip probability.

    Returns
    -------
    dict
        Keys: pi_I, pi_N, pi_M, weighted_zero_sum.
    """
    Delta = v_H - v_L
    s = mu * (1.0 - 2.0 * eta)

    pi_I = ((1.0 - s) / 2.0) * Delta
    pi_N = -(s / 2.0) * Delta
    pi_M = -mu * eta * Delta

    weighted = mu * pi_I + (1.0 - mu) * pi_N + pi_M

    return {"pi_I": pi_I, "pi_N": pi_N, "pi_M": pi_M, "weighted_zero_sum": weighted}


def gm_weighted_zero_sum_check(
    v_H: float, v_L: float, mu: float, eta: float, atol: float = 1e-12
) -> bool:
    """Verify weighted zero-sum accounting: mu*pi_I + (1-mu)*pi_N + pi_M = 0.

    Parameters
    ----------
    v_H, v_L, mu, eta : float
    atol : float
        Absolute tolerance.

    Returns
    -------
    bool
        True if identity holds within tolerance.
    """
    pnls = gm_exact_pnls(v_H, v_L, mu, eta)
    return abs(pnls["weighted_zero_sum"]) < atol


def gm_executed_price_wedge(
    v_H: float, v_L: float, mu: float, eta: float
) -> float:
    """Compute executed-price wedge -Cov(v - Q, y) analytically.

    This is the correct wedge formula in the GM model, where Q is the
    executed quote conditional on observed direction d_tilde AND the true
    trade side d.

    y = true signed direction in {+1, -1}.
    Q = ask when true buyer (d=+1), bid when true seller (d=-1).
    v - Q depends on true fundamental and executed price.

    The result should equal pi_M = -mu * eta * Delta.

    Parameters
    ----------
    v_H, v_L : float
        Fundamental values.
    mu : float
        Informed arrival probability.
    eta : float
        Direction flip probability.

    Returns
    -------
    float
        -Cov(v - Q, y) computed analytically via state enumeration.
    """
    Delta = v_H - v_L
    midpoint = (v_H + v_L) / 2.0
    ask, bid, _ = gm_quotes(v_H, v_L, mu, eta)

    # State enumeration: (v_state, trader_type, true_dir, obs_dir)
    # Joint distribution:
    # P(v_H) = 1/2, P(v_L) = 1/2
    # P(informed|v_H) = mu (buys), P(informed|v_L) = mu (sells)
    # P(noise, buy) = (1-mu)*1/2, P(noise, sell) = (1-mu)*1/2
    # Observed direction: d_tilde = d with prob (1-eta), -d with prob eta

    outcomes = enumerate_gm_outcomes(v_H, v_L, mu, eta)

    # Cov(v-Q, y) = E[(v-Q)*y] - E[v-Q]*E[y]
    v_minus_Q = outcomes["v"] - outcomes["Q_executed"]
    y = outcomes["true_direction"]
    prob = outcomes["prob"]

    E_vmQ = np.sum(v_minus_Q * prob)
    E_y = np.sum(y * prob)
    E_vmQ_y = np.sum(v_minus_Q * y * prob)

    cov_vmQ_y = E_vmQ_y - E_vmQ * E_y
    return -cov_vmQ_y


def gm_single_price_residual(
    v_H: float, v_L: float, mu: float, eta: float
) -> float:
    """Compute -Cov(v - E[v|d_tilde], y) to show non-equivalence with pi_M.

    In GM, E[v|d_tilde] is a single function of observed direction but the
    quotes are side-dependent (ask for buys, bid for sells). This formula
    does NOT equal pi_M, confirming the single-price shortcut is invalid here.

    Formula: -Cov(v - E[v|d_tilde], y) = -2*mu*eta*(1-eta)*Delta != pi_M

    Parameters
    ----------
    v_H, v_L : float
    mu : float
    eta : float

    Returns
    -------
    float
        -Cov(v - E[v|d_tilde], y) != pi_M in general.
    """
    Delta = v_H - v_L
    # For d_tilde=+1, E[v|d_tilde=+1] = midpoint + s*Delta/2 (the ask)
    # For d_tilde=-1, E[v|d_tilde=-1] = midpoint - s*Delta/2 (the bid)
    # These happen to be the same as ask/bid when E[v|d_tilde] = E[v| observed buy]
    # The non-equivalence comes from the cross terms with eta.
    # -Cov(v - E[v|d_tilde], y) = -2*mu*eta*(1-eta)*Delta
    return -2.0 * mu * eta * (1.0 - eta) * Delta


def enumerate_gm_outcomes(
    v_H: float, v_L: float, mu: float, eta: float
) -> pd.DataFrame:
    """Enumerate all state combinations with probabilities and P&Ls.

    States: (v_state in {H,L}, trader_type in {I,N}, true_dir in {+1,-1},
             obs_dir in {+1,-1}).

    For informed (mu):
        v_H -> buy (d=+1), v_L -> sell (d=-1)
    For noise ((1-mu)):
        buy (d=+1) or sell (d=-1) each with prob 1/2

    Privacy channel:
        obs_dir = true_dir with prob (1-eta), -true_dir with prob eta

    Execution rule:
        Maker sees obs_dir; quotes ask if obs_dir=+1, bid if obs_dir=-1.
        Settlement on TRUE direction d.
        A true buyer (d=+1) executes at the maker's quoted ask (based on obs_dir).
        A true seller (d=-1) executes at the maker's quoted bid (based on obs_dir).

    Parameters
    ----------
    v_H, v_L, mu, eta : float

    Returns
    -------
    pd.DataFrame
        Columns: v_state, trader_type, true_direction, obs_direction, prob,
                 v, ask_quote, bid_quote, Q_executed, maker_pnl, informed_pnl, noise_pnl.
    """
    ask, bid, _ = gm_quotes(v_H, v_L, mu, eta)
    rows = []

    for v_state, v_val, base_informed_dir in [
        ("H", v_H, +1),
        ("L", v_L, -1),
    ]:
        p_v = 0.5  # prior on v_H or v_L

        # Informed trader
        true_dir = base_informed_dir
        for obs_dir, p_flip in [(true_dir, 1 - eta), (-true_dir, eta)]:
            prob = p_v * mu * p_flip
            # Equilibrium ask/bid already incorporate η.
            # Settlement executes at the TRUE-side quote: ask for a true buy,
            # bid for a true sell (regardless of obs_dir which only shifts the
            # equilibrium quote levels through s = mu*(1-2*eta)).
            Q = ask if true_dir > 0 else bid
            maker_pnl = (Q - v_val) * true_dir
            informed_pnl = (v_val - Q) * true_dir
            rows.append(
                {
                    "v_state": v_state,
                    "trader_type": "informed",
                    "true_direction": true_dir,
                    "obs_direction": obs_dir,
                    "prob": prob,
                    "v": v_val,
                    "Q_executed": Q,
                    "maker_pnl": maker_pnl,
                    "informed_pnl": informed_pnl,
                    "noise_pnl": 0.0,
                }
            )

        # Noise trader (buys and sells equiprobably)
        for true_dir_noise in [+1, -1]:
            p_noise_dir = 0.5
            for obs_dir, p_flip in [(true_dir_noise, 1 - eta), (-true_dir_noise, eta)]:
                prob = p_v * (1 - mu) * p_noise_dir * p_flip
                # Execute at TRUE-side equilibrium quote (same reasoning as
                # informed block above)
                Q = ask if true_dir_noise > 0 else bid
                maker_pnl = (Q - v_val) * true_dir_noise
                noise_pnl = (v_val - Q) * true_dir_noise
                rows.append(
                    {
                        "v_state": v_state,
                        "trader_type": "noise",
                        "true_direction": true_dir_noise,
                        "obs_direction": obs_dir,
                        "prob": prob,
                        "v": v_val,
                        "Q_executed": Q,
                        "maker_pnl": maker_pnl,
                        "informed_pnl": 0.0,
                        "noise_pnl": noise_pnl,
                    }
                )

    return pd.DataFrame(rows)


def gm_parameter_sweep(
    v_H: float,
    v_L: float,
    mu: float,
    eta_values: list[float] | None = None,
) -> pd.DataFrame:
    """Sweep over eta values and compute GM outputs.

    Parameters
    ----------
    v_H, v_L : float
    mu : float
    eta_values : list[float] | None
        Default: 50 evenly spaced values in [0, 0.5].

    Returns
    -------
    pd.DataFrame
        Columns: eta, ask, bid, spread, pi_I, pi_N, pi_M, subsidy.
    """
    if eta_values is None:
        eta_values = list(np.linspace(0.0, 0.5, 51))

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


def gm_dp_interpretation(
    v_H: float,
    v_L: float,
    mu: float,
    epsilon_dp_values: list[float] | None = None,
) -> pd.DataFrame:
    """Map epsilon_DP to eta via randomized response and compute subsidy.

    eta = 1 / (1 + exp(epsilon_DP))
    |pi_M| = mu * Delta / (1 + exp(epsilon_DP))

    Parameters
    ----------
    v_H, v_L : float
    mu : float
    epsilon_dp_values : list[float] | None
        Default: logspace from 0.1 to 5.

    Returns
    -------
    pd.DataFrame
        Columns: epsilon_DP, eta, spread, subsidy.
    """
    if epsilon_dp_values is None:
        epsilon_dp_values = list(np.linspace(0.1, 5.0, 30))

    Delta = v_H - v_L
    rows = []
    for eps_dp in epsilon_dp_values:
        eta = 1.0 / (1.0 + np.exp(eps_dp))
        _, _, spread = gm_quotes(v_H, v_L, mu, eta)
        subsidy = mu * eta * Delta
        rows.append(
            {
                "epsilon_DP": eps_dp,
                "eta": eta,
                "spread": spread,
                "subsidy": subsidy,
            }
        )
    return pd.DataFrame(rows)
