r"""Brownian motion and geometric Brownian motion.

These are the building blocks of every model in the package. Standard Brownian
motion (the Wiener process) :math:`W_t` is the continuous-time limit of a random
walk and is characterised by:

* :math:`W_0 = 0`;
* independent increments;
* :math:`W_t - W_s \sim \mathcal{N}(0,\, t-s)` for :math:`s < t`;
* almost-surely continuous sample paths.

Geometric Brownian motion (GBM) is the classic model for a non-dividend-paying
asset price under the physical measure,

.. math::

    dS_t = \mu S_t\,dt + \sigma S_t\,dW_t,

whose closed-form solution --- obtained by applying Ito's lemma to
:math:`\log S_t` --- is

.. math::

    S_t = S_0 \exp\!\Big[(\mu - \tfrac{1}{2}\sigma^2)t + \sigma W_t\Big].

STAT 212 hooks: Brownian motion, quadratic variation, Ito's lemma.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["simulate_brownian_motion", "simulate_gbm"]


def simulate_brownian_motion(
    n_steps: int,
    T: float = 1.0,
    n_paths: int = 1,
    *,
    seed: int | None = None,
) -> NDArray[np.float64]:
    """Simulate standard Brownian motion on a uniform grid of ``[0, T]``.

    Parameters
    ----------
    n_steps:
        Number of time steps; the returned array has ``n_steps + 1`` columns.
    T:
        Time horizon.
    n_paths:
        Number of independent sample paths.
    seed:
        Optional RNG seed for reproducibility.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(n_paths, n_steps + 1)`` with ``W[:, 0] == 0``.
    """
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    dt = T / n_steps
    rng = np.random.default_rng(seed)
    increments = rng.normal(0.0, np.sqrt(dt), size=(n_paths, n_steps))
    paths = np.zeros((n_paths, n_steps + 1))
    paths[:, 1:] = np.cumsum(increments, axis=1)
    return paths


def simulate_gbm(
    s0: float,
    mu: float,
    sigma: float,
    n_steps: int,
    T: float = 1.0,
    n_paths: int = 1,
    *,
    seed: int | None = None,
) -> NDArray[np.float64]:
    """Simulate geometric Brownian motion using the exact log-Euler solution.

    Because GBM has a closed-form solution, we sample the log-increments
    directly rather than discretising the SDE, which removes discretisation bias.

    Returns
    -------
    numpy.ndarray
        Prices of shape ``(n_paths, n_steps + 1)`` with ``S[:, 0] == s0``.
    """
    if s0 <= 0:
        raise ValueError("s0 must be positive")
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    dt = T / n_steps
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(size=(n_paths, n_steps))
    log_increments = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    log_paths = np.empty((n_paths, n_steps + 1))
    log_paths[:, 0] = np.log(s0)
    log_paths[:, 1:] = np.log(s0) + np.cumsum(log_increments, axis=1)
    return np.exp(log_paths)
