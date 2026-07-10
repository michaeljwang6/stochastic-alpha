"""Shared pytest fixtures."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(212)


@pytest.fixture
def cointegrated_prices(rng: np.random.Generator) -> pd.DataFrame:
    """Two synthetic price series that are cointegrated by construction.

    ``x`` is a random walk; ``y = 2*x + stationary_OU_noise``. The spread
    ``y - 2x`` is therefore stationary, so the pair must test as cointegrated.
    """
    n = 750
    x = 100 + np.cumsum(rng.normal(0, 1, n))
    # Stationary OU-like noise around zero.
    noise = np.zeros(n)
    for t in range(1, n):
        noise[t] = 0.9 * noise[t - 1] + rng.normal(0, 1)
    y = 2.0 * x + noise
    idx = pd.bdate_range("2018-01-01", periods=n)
    return pd.DataFrame({"Y": y, "X": x}, index=idx)
