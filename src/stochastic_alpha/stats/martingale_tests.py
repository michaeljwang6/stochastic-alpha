r"""Martingale / predictability diagnostics.

If log-prices follow a martingale --- the theoretical baseline under weak-form
market efficiency --- then returns are unpredictable and the variance of
:math:`q`-period returns grows *linearly* in :math:`q`. The Lo-MacKinlay
variance-ratio statistic

.. math::

    VR(q) = \frac{\operatorname{Var}\!\big(r_t(q)\big)}{q\,\operatorname{Var}(r_t)}

tests exactly this: :math:`VR(q)=1` under the martingale null, :math:`VR(q)>1`
signals positive autocorrelation (trending), and :math:`VR(q)<1` signals mean
reversion. This module is the honest counterweight to the trading strategy: it
*quantifies* how far a series departs from unpredictability instead of assuming
an edge exists.

STAT 212 hooks: martingales, the efficient-market/random-walk hypothesis, and
the distinction between "no drift" and "no predictability".
"""

from __future__ import annotations

from dataclasses import dataclass
from math import erf, sqrt

import numpy as np
from numpy.typing import ArrayLike

__all__ = [
    "VarianceRatioResult",
    "variance_ratio",
    "RunsTestResult",
    "runs_test",
]


def _normal_two_sided_pvalue(z: float) -> float:
    """Two-sided p-value of a standard normal statistic."""
    return float(2.0 * (1.0 - 0.5 * (1.0 + erf(abs(z) / sqrt(2.0)))))


@dataclass(frozen=True)
class VarianceRatioResult:
    """Result of a Lo-MacKinlay variance-ratio test."""

    q: int
    vr: float
    z_stat: float
    pvalue: float

    @property
    def interpretation(self) -> str:
        if self.pvalue >= 0.05:
            return "consistent with a martingale (no linear predictability)"
        return "mean-reverting (VR<1)" if self.vr < 1 else "trending (VR>1)"


def variance_ratio(returns: ArrayLike, q: int) -> VarianceRatioResult:
    r"""Lo-MacKinlay (1988) variance-ratio test with heteroskedasticity-robust SE.

    Uses overlapping :math:`q`-period returns and the unbiased overlapping
    variance estimator. The robust standard error allows for conditional
    heteroskedasticity, so a rejection reflects genuine autocorrelation rather
    than time-varying volatility.
    """
    if q < 2:
        raise ValueError("q must be >= 2")
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    n = r.size
    if n <= q:
        raise ValueError("need more observations than q")

    mu = r.mean()
    var_1 = np.sum((r - mu) ** 2) / (n - 1)

    # Overlapping q-period returns (sum of q consecutive one-period returns).
    rolling_sum = np.convolve(r, np.ones(q), mode="valid")  # length n - q + 1
    m = q * (n - q + 1) * (1.0 - q / n)
    var_q = np.sum((rolling_sum - q * mu) ** 2) / m
    vr = var_q / var_1

    # Heteroskedasticity-robust variance of VR (Lo & MacKinlay, 1988, eq. 2.20).
    e2 = (r - mu) ** 2
    denom = np.sum(e2) ** 2
    phi = 0.0
    for j in range(1, q):
        delta_j = np.sum(e2[j:] * e2[:-j]) / denom
        phi += (2.0 * (q - j) / q) ** 2 * delta_j

    z = float((vr - 1.0) / np.sqrt(phi)) if phi > 0 else float("nan")
    pvalue = _normal_two_sided_pvalue(z) if np.isfinite(z) else float("nan")
    return VarianceRatioResult(q=q, vr=float(vr), z_stat=z, pvalue=pvalue)


@dataclass(frozen=True)
class RunsTestResult:
    """Result of a Wald-Wolfowitz runs test on the sign of returns."""

    n_runs: int
    expected_runs: float
    z_stat: float
    pvalue: float

    @property
    def is_random(self) -> bool:
        """Fail to reject randomness at the 5% level?"""
        return self.pvalue >= 0.05


def runs_test(returns: ArrayLike) -> RunsTestResult:
    """Wald-Wolfowitz runs test: are the signs of returns randomly ordered?

    Too few runs indicates trending (signs cluster); too many indicates
    excessive alternation (mean reversion). Under randomness the run count is
    asymptotically normal.
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    signs = np.sign(r - np.median(r))
    signs = signs[signs != 0]
    n = signs.size
    if n < 2:
        raise ValueError("not enough non-zero observations")

    n1 = int(np.sum(signs > 0))
    n2 = int(np.sum(signs < 0))
    n_runs = 1 + int(np.sum(signs[1:] != signs[:-1]))

    expected = 1.0 + 2.0 * n1 * n2 / n
    variance = 2.0 * n1 * n2 * (2.0 * n1 * n2 - n) / (n**2 * (n - 1))
    z = float((n_runs - expected) / np.sqrt(variance)) if variance > 0 else float("nan")
    pvalue = _normal_two_sided_pvalue(z) if np.isfinite(z) else float("nan")
    return RunsTestResult(n_runs=n_runs, expected_runs=expected, z_stat=z, pvalue=pvalue)
