"""Tests for cointegration detection and pair screening."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

from stochastic_alpha.signals.pairs import find_cointegrated_pairs  # noqa: E402
from stochastic_alpha.stats.cointegration import engle_granger  # noqa: E402
from stochastic_alpha.stats.martingale_tests import variance_ratio  # noqa: E402


def test_engle_granger_detects_cointegration(cointegrated_prices: pd.DataFrame):
    res = engle_granger(
        cointegrated_prices["Y"].to_numpy(), cointegrated_prices["X"].to_numpy()
    )
    assert res.is_cointegrated
    assert np.isclose(res.hedge_ratio, 2.0, atol=0.2)


def test_find_pairs_returns_the_planted_pair(cointegrated_prices: pd.DataFrame):
    pairs = find_cointegrated_pairs(cointegrated_prices, use_log=False)
    assert pairs, "expected to find the planted cointegrated pair"
    top = pairs[0]
    assert {top.asset_y, top.asset_x} == {"Y", "X"}


def test_variance_ratio_near_one_for_iid(rng: np.random.Generator):
    # IID returns => martingale => VR(q) ~ 1 and we should not reject.
    returns = rng.normal(0, 0.01, 5000)
    res = variance_ratio(returns, q=4)
    assert abs(res.vr - 1.0) < 0.1
    assert res.pvalue > 0.05
