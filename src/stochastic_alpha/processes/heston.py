r"""Heston stochastic-volatility model.

The Heston (1993) model lets volatility itself be a mean-reverting diffusion,
which reproduces the volatility smile/skew that constant-volatility
Black-Scholes cannot. Under the risk-neutral measure :math:`\mathbb{Q}`,

.. math::

    dS_t &= r S_t\,dt + \sqrt{v_t}\,S_t\,dW_t^S, \\
    dv_t &= \kappa(\theta - v_t)\,dt + \xi\sqrt{v_t}\,dW_t^v, \\
    d\langle W^S, W^v\rangle_t &= \rho\,dt.

The variance process :math:`v_t` is a Cox-Ingersoll-Ross (square-root)
diffusion; the Feller condition :math:`2\kappa\theta \ge \xi^2` keeps it
strictly positive.

STAT 212 hooks: coupled SDEs, correlated Brownian motions, multi-dimensional
Ito's lemma, and mean-reverting (CIR) diffusions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

__all__ = ["HestonParams", "simulate_heston"]


@dataclass(frozen=True)
class HestonParams:
    """Parameters of the Heston model (under the risk-neutral measure)."""

    kappa: float  # variance mean-reversion speed
    theta: float  # long-run variance
    xi: float  # vol-of-vol
    rho: float  # correlation between price and variance shocks
    v0: float  # initial variance

    @property
    def feller_satisfied(self) -> bool:
        """Whether the Feller condition ``2*kappa*theta >= xi**2`` holds."""
        return 2.0 * self.kappa * self.theta >= self.xi**2


def simulate_heston(
    s0: float,
    r: float,
    params: HestonParams,
    n_steps: int,
    T: float = 1.0,
    n_paths: int = 1,
    *,
    seed: int | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Simulate Heston price and variance paths (full-truncation Euler scheme).

    The full-truncation scheme of Lord, Koekkoek & van Dijk (2010) floors the
    variance at zero inside the drift and diffusion terms, which keeps the
    variance process well defined even when the Feller condition fails.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        ``(prices, variances)``, each of shape ``(n_paths, n_steps + 1)``.
    """
    dt = T / n_steps
    sqrt_dt = np.sqrt(dt)
    rng = np.random.default_rng(seed)
    kappa, theta, xi, rho, v0 = (
        params.kappa,
        params.theta,
        params.xi,
        params.rho,
        params.v0,
    )

    s = np.empty((n_paths, n_steps + 1))
    v = np.empty((n_paths, n_steps + 1))
    s[:, 0] = s0
    v[:, 0] = v0

    for t in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = rng.standard_normal(n_paths)
        dw_s = sqrt_dt * z1
        dw_v = sqrt_dt * (rho * z1 + np.sqrt(1.0 - rho**2) * z2)

        v_pos = np.maximum(v[:, t], 0.0)  # full truncation
        v[:, t + 1] = v[:, t] + kappa * (theta - v_pos) * dt + xi * np.sqrt(v_pos) * dw_v
        s[:, t + 1] = s[:, t] * np.exp((r - 0.5 * v_pos) * dt + np.sqrt(v_pos) * dw_s)

    return s, v
