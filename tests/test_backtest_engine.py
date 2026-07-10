"""Tests for the backtest engine: no look-ahead and correct cost accounting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from stochastic_alpha.backtest.costs import LinearCost
from stochastic_alpha.backtest.engine import Backtester, walk_forward_splits


def _prices(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    a = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    b = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame({"A": a, "B": b}, index=idx)


def test_zero_weights_zero_return():
    prices = _prices()
    weights = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    result = Backtester(cost_model=LinearCost(0, 0)).run(prices, weights)
    assert np.allclose(result.returns.to_numpy(), 0.0)


def test_no_lookahead_first_period_return_is_zero():
    # With weights lagged one period, the very first period cannot earn a return.
    prices = _prices()
    weights = (
        pd.DataFrame(1.0, index=prices.index, columns=["A"])
        .reindex(columns=prices.columns)
        .fillna(0.0)
    )
    result = Backtester(cost_model=LinearCost(0, 0)).run(prices, weights)
    assert result.gross_returns.iloc[0] == 0.0


def test_costs_reduce_returns():
    prices = _prices()
    # A strategy that flips exposure every day to force turnover.
    signal = pd.Series(
        np.where(np.arange(len(prices)) % 2 == 0, 1.0, -1.0), index=prices.index
    )
    weights = pd.DataFrame({"A": signal, "B": 0.0}, index=prices.index)
    gross = Backtester(cost_model=LinearCost(0, 0)).run(prices, weights)
    net = Backtester(cost_model=LinearCost(10, 5)).run(prices, weights)
    assert net.returns.sum() < gross.returns.sum()
    assert (net.costs >= 0).all()


def test_walk_forward_splits_are_ordered():
    idx = pd.RangeIndex(100)
    splits = walk_forward_splits(idx, n_splits=4)
    assert len(splits) == 4
    for train, test in splits:
        assert train.max() < test.min()  # train strictly precedes test
