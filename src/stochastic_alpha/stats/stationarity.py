r"""Stationarity diagnostics for spreads and cointegration residuals.

A tradable mean-reversion spread must be (weakly) stationary: its statistical
properties should not drift over time. The augmented Dickey-Fuller (ADF) test
checks the null hypothesis of a unit root (non-stationary) against the
alternative of stationarity. The *half-life* summarises how quickly the spread
reverts and is estimated from the discrete-time analogue of the OU
mean-reversion speed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

__all__ = ["ADFResult", "adf_test", "half_life"]


@dataclass(frozen=True)
class ADFResult:
    """Result of an augmented Dickey-Fuller test."""

    statistic: float
    pvalue: float
    used_lag: int
    n_obs: int
    critical_values: dict[str, float] = field(default_factory=dict)

    @property
    def is_stationary(self) -> bool:
        """Reject the unit-root null at the 5% level?"""
        return self.pvalue < 0.05


def adf_test(series: ArrayLike, **kwargs: object) -> ADFResult:
    """Augmented Dickey-Fuller test (thin wrapper over ``statsmodels``)."""
    from statsmodels.tsa.stattools import adfuller

    arr = np.asarray(series, dtype=float)
    arr = arr[~np.isnan(arr)]
    stat, pvalue, used_lag, n_obs, crit, _ = adfuller(arr, **kwargs)
    return ADFResult(
        statistic=float(stat),
        pvalue=float(pvalue),
        used_lag=int(used_lag),
        n_obs=int(n_obs),
        critical_values={k: float(v) for k, v in crit.items()},
    )


def half_life(spread: ArrayLike) -> float:
    r"""Half-life of mean reversion, estimated from a discrete OU/AR(1) fit.

    Regress the change :math:`\Delta X_t = a + \lambda X_{t-1} + \varepsilon_t`.
    For a mean-reverting series :math:`\lambda < 0`, and the continuous-time
    speed is :math:`\kappa = -\ln(1 + \lambda)`, giving a half-life of
    :math:`\ln 2 / \kappa`. We report ``inf`` when no reversion is detected.
    """
    arr = np.asarray(spread, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size < 3:
        return float("inf")
    dx = np.diff(arr)
    x_lag = arr[:-1]
    lam, _ = np.polyfit(x_lag, dx, 1)
    if lam >= 0:
        return float("inf")
    kappa = -np.log1p(lam)
    return float(np.log(2.0) / kappa)
