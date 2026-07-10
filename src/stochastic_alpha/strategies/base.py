r"""Strategy base class.

A strategy is anything that turns a price panel into a panel of target weights.
Keeping this interface tiny means new ideas (a Kalman-filtered hedge ratio, a
basket built from a Johansen eigenvector, a regime-switching overlay) slot in
without touching the backtester.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from ..backtest.engine import Backtester, BacktestResult

__all__ = ["Strategy"]


class Strategy(ABC):
    """Abstract base class for weight-generating strategies."""

    name: str = "strategy"

    @abstractmethod
    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Return target weights (dates x assets) given a price panel."""

    def backtest(
        self,
        prices: pd.DataFrame,
        backtester: Backtester | None = None,
        *,
        n_trials: int = 1,
    ) -> BacktestResult:
        """Generate weights and run them through the backtester."""
        bt = backtester or Backtester()
        weights = self.generate_weights(prices)
        return bt.run(prices, weights, n_trials=n_trials)
