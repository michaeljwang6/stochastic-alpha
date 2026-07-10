r"""Black-Scholes-Merton pricing via risk-neutral (martingale) valuation.

Under the risk-neutral measure :math:`\mathbb{Q}`, the discounted price
:math:`e^{-rt}S_t` is a martingale, and any European claim is priced as the
discounted expectation of its payoff. For a call this yields the closed form

.. math::

    C &= S_0 e^{-qT}\Phi(d_1) - K e^{-rT}\Phi(d_2), \\
    d_1 &= \frac{\ln(S_0/K) + (r - q + \tfrac{1}{2}\sigma^2)T}{\sigma\sqrt{T}},
    \qquad d_2 = d_1 - \sigma\sqrt{T}.

Equivalently, applying Ito's lemma to the option value and forming a
self-financing replicating portfolio gives the Black-Scholes PDE, whose solution
is the same formula (the Feynman-Kac theorem links the PDE and the expectation).

STAT 212 hooks: change of measure (Girsanov), martingale pricing, Ito's lemma,
and Feynman-Kac.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

OptionType = Literal["call", "put"]

__all__ = ["bs_price", "bs_greeks", "implied_vol", "Greeks"]


def _d1_d2(
    S: float, K: float, T: float, r: float, sigma: float, q: float
) -> tuple[float, float]:
    vol_sqrt_t = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


def bs_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option: OptionType = "call",
) -> float:
    """Black-Scholes price of a European option (continuous dividend yield ``q``)."""
    from scipy.stats import norm

    if T <= 0 or sigma <= 0:  # degenerate: return discounted intrinsic value
        intrinsic = max(S - K, 0.0) if option == "call" else max(K - S, 0.0)
        return float(intrinsic)

    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    disc_s = S * np.exp(-q * T)
    disc_k = K * np.exp(-r * T)
    if option == "call":
        return float(disc_s * norm.cdf(d1) - disc_k * norm.cdf(d2))
    return float(disc_k * norm.cdf(-d2) - disc_s * norm.cdf(-d1))


@dataclass(frozen=True)
class Greeks:
    """First-order (and gamma) option sensitivities."""

    delta: float
    gamma: float
    vega: float  # per 1.00 change in vol (divide by 100 for per-vol-point)
    theta: float  # per year (divide by 365 for per-calendar-day)
    rho: float


def bs_greeks(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option: OptionType = "call",
) -> Greeks:
    """Analytic Black-Scholes greeks."""
    from scipy.stats import norm

    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    pdf_d1 = norm.pdf(d1)
    disc_q = np.exp(-q * T)
    disc_r = np.exp(-r * T)
    sqrt_t = np.sqrt(T)

    gamma = disc_q * pdf_d1 / (S * sigma * sqrt_t)
    vega = S * disc_q * pdf_d1 * sqrt_t
    if option == "call":
        delta = disc_q * norm.cdf(d1)
        theta = (
            -S * disc_q * pdf_d1 * sigma / (2 * sqrt_t)
            - r * K * disc_r * norm.cdf(d2)
            + q * S * disc_q * norm.cdf(d1)
        )
        rho = K * T * disc_r * norm.cdf(d2)
    else:
        delta = -disc_q * norm.cdf(-d1)
        theta = (
            -S * disc_q * pdf_d1 * sigma / (2 * sqrt_t)
            + r * K * disc_r * norm.cdf(-d2)
            - q * S * disc_q * norm.cdf(-d1)
        )
        rho = -K * T * disc_r * norm.cdf(-d2)

    return Greeks(
        delta=float(delta),
        gamma=float(gamma),
        vega=float(vega),
        theta=float(theta),
        rho=float(rho),
    )


def implied_vol(
    price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float = 0.0,
    option: OptionType = "call",
    *,
    vol_bounds: tuple[float, float] = (1e-6, 5.0),
) -> float:
    """Invert Black-Scholes for the implied volatility via Brent's method.

    Returns ``nan`` if the target price is outside the no-arbitrage range
    reachable on ``vol_bounds`` (so the root cannot be bracketed).
    """
    from scipy.optimize import brentq

    def objective(sigma: float) -> float:
        return bs_price(S, K, T, r, sigma, q, option) - price

    lo, hi = vol_bounds
    try:
        return float(brentq(objective, lo, hi, maxiter=200, xtol=1e-8))
    except ValueError:
        return float("nan")
