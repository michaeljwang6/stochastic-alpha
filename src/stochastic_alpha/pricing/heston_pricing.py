r"""Heston option pricing and calibration.

Two routes are provided:

* :func:`heston_mc_price` --- Monte-Carlo pricing built on the path simulator in
  :mod:`stochastic_alpha.processes.heston`. Fully functional; converges slowly
  (standard error :math:`\propto 1/\sqrt{N}`) but needs no special functions.
* :func:`calibrate_heston` --- fit Heston parameters to a market implied-vol
  surface. Left as an extension point: naive MC-in-the-loop calibration is too
  slow, so this should be backed by the semi-analytic characteristic-function
  pricer (Heston 1993 / Carr-Madan FFT) first.

STAT 212 hooks: risk-neutral valuation as a discounted expectation, and
Monte-Carlo estimation of that expectation from simulated SDE paths.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from ..processes.heston import HestonParams, simulate_heston

OptionType = Literal["call", "put"]

__all__ = ["heston_mc_price", "calibrate_heston"]


def heston_mc_price(
    s0: float,
    K: float,
    T: float,
    r: float,
    params: HestonParams,
    option: OptionType = "call",
    *,
    n_steps: int = 252,
    n_paths: int = 100_000,
    seed: int | None = None,
) -> tuple[float, float]:
    """Monte-Carlo price of a European option under Heston dynamics.

    Returns
    -------
    tuple[float, float]
        ``(price, standard_error)``. The standard error is the Monte-Carlo
        sampling error of the price estimate, useful for judging convergence.
    """
    prices, _ = simulate_heston(s0, r, params, n_steps, T, n_paths, seed=seed)
    terminal = prices[:, -1]
    if option == "call":
        payoff = np.maximum(terminal - K, 0.0)
    else:
        payoff = np.maximum(K - terminal, 0.0)
    discounted = np.exp(-r * T) * payoff
    price = float(discounted.mean())
    std_err = float(discounted.std(ddof=1) / np.sqrt(n_paths))
    return price, std_err


def calibrate_heston(
    market_surface: object,
    s0: float,
    r: float,
) -> HestonParams:  # pragma: no cover - intentional extension point
    """Calibrate Heston parameters to a market implied-vol surface.

    Not yet implemented. Intended pipeline:

    1. Implement a semi-analytic pricer (Heston characteristic function +
       numerical integration, or Carr-Madan FFT) so a full surface prices in
       milliseconds.
    2. Minimise the weighted squared error between model and market implied vols
       over ``(kappa, theta, xi, rho, v0)`` with a bounded least-squares solver
       (e.g. ``scipy.optimize.least_squares``), enforcing the Feller condition.

    See docs/roadmap.md.
    """
    raise NotImplementedError(
        "Heston calibration requires the characteristic-function pricer; "
        "see docs/roadmap.md. Use heston_mc_price() for forward pricing."
    )
