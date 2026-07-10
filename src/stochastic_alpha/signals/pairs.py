r"""Pair selection and spread-signal construction --- the flagship stat-arb pipeline.

Workflow
--------
1. :func:`find_cointegrated_pairs` screens a universe for cointegrated pairs and
   keeps those whose spread has a sensible mean-reversion half-life.
2. :func:`construct_spread` builds the (log-price) spread from a chosen pair's
   hedge ratio.
3. :func:`rolling_zscore` standardises the spread against a trailing window.
4. :func:`zscore_signals` turns the z-score into a stateful long/short/flat
   position using an entry/exit band.

The z-score is the empirical stand-in for the OU deviation
:math:`(X_t - \theta)/\sigma_{\text{stationary}}`: trade when the spread is far
from its mean, close as it reverts.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from ..stats.cointegration import engle_granger
from ..stats.stationarity import half_life

__all__ = [
    "Pair",
    "find_cointegrated_pairs",
    "construct_spread",
    "rolling_zscore",
    "zscore_signals",
]


@dataclass
class Pair:
    """A cointegrated pair and its fitted spread relationship."""

    asset_y: str
    asset_x: str
    hedge_ratio: float  # beta:  spread = y - (intercept + beta * x)
    intercept: float
    pvalue: float
    half_life: float


def find_cointegrated_pairs(
    prices: pd.DataFrame,
    pvalue_threshold: float = 0.05,
    *,
    use_log: bool = True,
    min_obs: int = 60,
    max_half_life: float = 252.0,
    min_half_life: float = 1.0,
) -> list[Pair]:
    """Screen a price panel for tradable cointegrated pairs.

    Every unordered pair is tested with Engle-Granger; survivors must clear the
    p-value threshold *and* have a half-life in ``[min_half_life,
    max_half_life]`` (too fast is noise/microstructure, too slow ties up capital).

    Note
    ----
    Testing all pairs is multiple hypothesis testing --- with ``k`` assets you
    run ``k*(k-1)/2`` tests, so some will pass by chance. Treat the output as
    *candidates* to validate out-of-sample, not as confirmed edges. See
    :func:`stochastic_alpha.backtest.metrics.deflated_sharpe_ratio`.
    """
    px = np.log(prices) if use_log else prices
    tickers = list(px.columns)
    found: list[Pair] = []

    for a, b in combinations(tickers, 2):
        sub = px[[a, b]].dropna()
        if len(sub) < min_obs:
            continue
        res = engle_granger(sub[a].to_numpy(), sub[b].to_numpy())
        if res.adf_pvalue >= pvalue_threshold:
            continue
        hl = half_life(res.spread)
        if not (min_half_life <= hl <= max_half_life):
            continue
        found.append(
            Pair(
                asset_y=a,
                asset_x=b,
                hedge_ratio=res.hedge_ratio,
                intercept=res.intercept,
                pvalue=res.adf_pvalue,
                half_life=hl,
            )
        )

    return sorted(found, key=lambda p: p.pvalue)


def construct_spread(
    prices: pd.DataFrame, pair: Pair, *, use_log: bool = True
) -> pd.Series:
    """Build the spread series ``y - (intercept + beta * x)`` for a pair."""
    px = np.log(prices) if use_log else prices
    spread = px[pair.asset_y] - (pair.intercept + pair.hedge_ratio * px[pair.asset_x])
    return spread.rename("spread")


def rolling_zscore(spread: pd.Series, window: int = 60) -> pd.Series:
    """Rolling z-score of the spread against a trailing window.

    Using a *trailing* window (not the full-sample mean/std) avoids look-ahead
    bias --- at each date only past data informs the standardisation.
    """
    mean = spread.rolling(window).mean()
    std = spread.rolling(window).std()
    return ((spread - mean) / std).rename("zscore")


def zscore_signals(
    spread: pd.Series,
    entry: float = 2.0,
    exit: float = 0.5,
    window: int = 60,
) -> pd.Series:
    """Convert a spread into stateful ``{-1, 0, +1}`` positions.

    ``+1`` = long the spread (long ``y``, short ``beta * x``); ``-1`` = short the
    spread; ``0`` = flat. A position opens when ``|z| >= entry`` and closes when
    ``|z| <= exit``, which introduces hysteresis and reduces churn near the mean.

    The returned positions are *contemporaneous* with the z-score; the backtest
    engine lags them by one period before applying returns, so there is no
    look-ahead.
    """
    z = rolling_zscore(spread, window).to_numpy()
    pos = np.zeros(len(z))
    state = 0
    for i, zi in enumerate(z):
        if np.isnan(zi):
            state = 0
        elif state == 0:
            if zi >= entry:
                state = -1  # spread rich -> expect fall -> short spread
            elif zi <= -entry:
                state = 1  # spread cheap -> expect rise -> long spread
        elif state == 1 and zi >= -exit or state == -1 and zi <= exit:
            state = 0
        pos[i] = state
    return pd.Series(pos, index=spread.index, name="position")
