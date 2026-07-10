r"""Ornstein-Uhlenbeck (OU) process --- the workhorse of the mean-reversion strategy.

The OU process is the unique strong solution of the linear SDE

.. math::

    dX_t = \kappa(\theta - X_t)\,dt + \sigma\,dW_t,

with :math:`\kappa > 0` the mean-reversion speed, :math:`\theta` the long-run
mean, and :math:`\sigma` the instantaneous volatility. Applying Ito's lemma to
:math:`f(t, X_t) = X_t e^{\kappa t}` yields the closed-form solution and the
Gaussian transition density

.. math::

    X_{t+\Delta} \mid X_t \sim \mathcal{N}\!\Big(
        \theta + (X_t-\theta)e^{-\kappa\Delta},\;
        \tfrac{\sigma^2}{2\kappa}\big(1 - e^{-2\kappa\Delta}\big)\Big).

Because the transition density is Gaussian and the sampled process is a
first-order autoregression in disguise, the exact conditional maximum-likelihood
estimator coincides with the OLS fit of :math:`X_{t+\Delta}` on :math:`X_t` ---
see :func:`fit_ou_mle`.

The *half-life* of mean reversion, :math:`\ln 2 / \kappa`, is the single most
useful number for trading: it is the time for a shock to decay by half and
therefore sets the natural holding period.

STAT 212 hooks: linear SDEs, Ito's lemma, Gaussian transition densities,
stationary distributions, and the diffusion/AR(1) correspondence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["OUParams", "simulate_ou", "fit_ou_mle"]


@dataclass(frozen=True)
class OUParams:
    """Fitted parameters of an Ornstein-Uhlenbeck process."""

    kappa: float  # mean-reversion speed
    theta: float  # long-run mean
    sigma: float  # instantaneous volatility
    dt: float  # sampling interval used when fitting

    @property
    def half_life(self) -> float:
        """Time for a deviation from ``theta`` to decay by half."""
        return float(np.log(2.0) / self.kappa) if self.kappa > 0 else float("inf")

    @property
    def stationary_std(self) -> float:
        """Standard deviation of the stationary (long-run) distribution."""
        return float(np.sqrt(self.sigma**2 / (2.0 * self.kappa)))


def simulate_ou(
    x0: float,
    kappa: float,
    theta: float,
    sigma: float,
    n_steps: int,
    T: float = 1.0,
    n_paths: int = 1,
    *,
    seed: int | None = None,
) -> NDArray[np.float64]:
    """Simulate an OU process using the *exact* Gaussian transition.

    Sampling from the exact transition density (rather than an Euler-Maruyama
    step) removes discretisation bias and is stable for any ``dt``.
    """
    if kappa <= 0:
        raise ValueError("kappa must be positive")
    dt = T / n_steps
    rng = np.random.default_rng(seed)
    exp_kdt = np.exp(-kappa * dt)
    cond_std = np.sqrt(sigma**2 * (1.0 - exp_kdt**2) / (2.0 * kappa))
    z = rng.standard_normal(size=(n_paths, n_steps))
    paths = np.empty((n_paths, n_steps + 1))
    paths[:, 0] = x0
    for t in range(n_steps):
        paths[:, t + 1] = theta + (paths[:, t] - theta) * exp_kdt + cond_std * z[:, t]
    return paths


def fit_ou_mle(x: ArrayLike, dt: float = 1.0) -> OUParams:
    r"""Fit OU parameters by exact conditional maximum likelihood (OLS AR(1)).

    We regress :math:`X_{t+1} = a + b\,X_t + \varepsilon_t`. Matching the OU
    transition moments gives

    * :math:`b = e^{-\kappa\,dt} \Rightarrow \kappa = -\ln b / dt`,
    * :math:`\theta = a / (1 - b)`,
    * :math:`\operatorname{Var}(\varepsilon) = \tfrac{\sigma^2}{2\kappa}(1-b^2)
      \Rightarrow \sigma = \sqrt{\operatorname{Var}(\varepsilon)\,2\kappa/(1-b^2)}`.

    Raises
    ------
    ValueError
        If the estimated AR(1) coefficient is not in ``(0, 1)`` --- i.e. the
        series shows no (finite, positive-speed) mean reversion.
    """
    arr = np.asarray(x, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size < 3:
        raise ValueError("need at least 3 observations to fit an OU process")

    x_t, x_next = arr[:-1], arr[1:]
    b, a = np.polyfit(x_t, x_next, 1)  # slope, intercept
    if not (0.0 < b < 1.0):
        raise ValueError(
            f"estimated AR(1) coefficient b={b:.4f} is not in (0, 1); "
            "the series does not look mean-reverting"
        )

    resid = x_next - (a + b * x_t)
    var_resid = float(np.var(resid, ddof=2))
    kappa = float(-np.log(b) / dt)
    theta = float(a / (1.0 - b))
    sigma = float(np.sqrt(var_resid * 2.0 * kappa / (1.0 - b**2)))
    return OUParams(kappa=kappa, theta=theta, sigma=sigma, dt=dt)
