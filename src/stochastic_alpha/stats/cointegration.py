r"""Cointegration tests for building tradable spreads.

Two non-stationary price series are *cointegrated* if some linear combination of
them is stationary. That stationary combination is exactly the mean-reverting
spread we want to trade. We provide the two standard tools:

* **Engle-Granger** (:func:`engle_granger`) --- a two-step residual test for a
  single pair, using MacKinnon critical values appropriate for estimated
  cointegrating residuals.
* **Johansen** (:func:`johansen`) --- a full-rank test that finds multiple
  cointegrating vectors across a basket of assets.

STAT 212 hooks: this is the empirical bridge from the OU model (a stationary
diffusion) to real, non-stationary price data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd

__all__ = ["EngleGrangerResult", "engle_granger", "johansen"]


@dataclass
class EngleGrangerResult:
    """Result of a two-step Engle-Granger cointegration test."""

    hedge_ratio: float  # beta in  y = alpha + beta * x + spread
    intercept: float
    adf_stat: float
    adf_pvalue: float
    spread: NDArray[np.float64]

    @property
    def is_cointegrated(self) -> bool:
        """Reject the no-cointegration null at the 5% level?"""
        return self.adf_pvalue < 0.05


def engle_granger(y: ArrayLike, x: ArrayLike) -> EngleGrangerResult:
    r"""Two-step Engle-Granger cointegration test for a single pair.

    Regress :math:`y = \alpha + \beta x + \text{spread}` by OLS to obtain the
    hedge ratio :math:`\beta`, then test the residual spread for a unit root.
    The p-value uses ``statsmodels.tsa.stattools.coint``, which applies the
    correct MacKinnon critical values for *estimated* cointegrating residuals
    (plain ADF critical values would be too optimistic here).
    """
    from statsmodels.tsa.stattools import coint

    y_arr = np.asarray(y, dtype=float)
    x_arr = np.asarray(x, dtype=float)
    beta, alpha = np.polyfit(x_arr, y_arr, 1)
    spread = y_arr - (alpha + beta * x_arr)

    t_stat, pvalue, _crit = coint(y_arr, x_arr)
    return EngleGrangerResult(
        hedge_ratio=float(beta),
        intercept=float(alpha),
        adf_stat=float(t_stat),
        adf_pvalue=float(pvalue),
        spread=spread,
    )


def johansen(prices: pd.DataFrame, det_order: int = 0, k_ar_diff: int = 1) -> Any:
    """Johansen cointegration test for a basket of assets.

    Returns the raw ``statsmodels`` result object, which exposes ``.lr1`` (trace
    statistics), ``.cvt`` (trace critical values at 90/95/99%), and ``.evec``
    (the cointegrating eigenvectors --- each column is a candidate hedge basket).

    Parameters
    ----------
    prices:
        DataFrame of (log-)prices, one column per asset.
    det_order:
        ``-1`` no deterministic term, ``0`` constant, ``1`` linear trend.
    k_ar_diff:
        Number of lagged differences in the VECM.
    """
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    return coint_johansen(np.asarray(prices, dtype=float), det_order, k_ar_diff)
