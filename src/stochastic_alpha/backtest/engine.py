r"""A vectorised, look-ahead-safe backtest engine.

The engine takes a panel of asset prices and a panel of *target weights* and
computes net-of-cost strategy returns. Two design choices make it suitable for
research rather than just demonstration:

1. **No look-ahead.** Weights are lagged one period before being multiplied by
   returns, so a position decided using information up to close on day ``t`` only
   earns the return from ``t`` to ``t+1``.
2. **Costs are first-class.** Turnover is charged every period through a
   pluggable :class:`~stochastic_alpha.backtest.costs.CostModel`, so the
   reported P&L is net of trading frictions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .costs import CostModel, LinearCost
from .metrics import summary


@dataclass
class BacktestResult:
    """Container for backtest output and derived diagnostics."""

    returns: pd.Series  # net strategy returns per period
    gross_returns: pd.Series
    costs: pd.Series
    turnover: pd.Series
    weights: pd.DataFrame
    equity_curve: pd.Series
    metrics: dict[str, float] = field(default_factory=dict)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        m = self.metrics
        return (
            "BacktestResult("
            f"sharpe={m.get('sharpe', float('nan')):.2f}, "
            f"ann_return={m.get('annualised_return', float('nan')):.2%}, "
            f"max_dd={m.get('max_drawdown', float('nan')):.2%})"
        )


class Backtester:
    """Vectorised backtester for weight-based strategies."""

    def __init__(
        self,
        cost_model: CostModel | None = None,
        periods_per_year: int = 252,
    ) -> None:
        self.cost_model: CostModel = cost_model or LinearCost()
        self.periods_per_year = periods_per_year

    def run(
        self,
        prices: pd.DataFrame,
        weights: pd.DataFrame,
        *,
        n_trials: int = 1,
    ) -> BacktestResult:
        """Backtest ``weights`` against ``prices``.

        Parameters
        ----------
        prices:
            Asset price panel (dates x assets).
        weights:
            Target weights (dates x assets), aligned to ``prices`` columns.
        n_trials:
            Number of configurations tried during research; passed to the
            metrics summary so a deflated Sharpe can be reported.
        """
        prices = prices.sort_index()
        weights = weights.reindex(index=prices.index, columns=prices.columns).fillna(0.0)

        asset_returns = prices.pct_change().fillna(0.0)

        # Lag weights by one period: decisions on day t earn returns t -> t+1.
        lagged_weights = weights.shift(1).fillna(0.0)
        gross_returns = (lagged_weights * asset_returns).sum(axis=1)

        # Turnover is the L1 change in target weights (fraction of book traded).
        turnover = weights.diff().abs().sum(axis=1).fillna(0.0)
        costs = self.cost_model(turnover)

        net_returns = (gross_returns - costs).rename("returns")
        equity_curve = (1.0 + net_returns).cumprod().rename("equity")

        metrics = summary(
            net_returns,
            turnover=turnover,
            periods_per_year=self.periods_per_year,
            n_trials=n_trials,
        )

        return BacktestResult(
            returns=net_returns,
            gross_returns=gross_returns.rename("gross_returns"),
            costs=costs.rename("costs"),
            turnover=turnover.rename("turnover"),
            weights=weights,
            equity_curve=equity_curve,
            metrics=metrics,
        )


def walk_forward_splits(
    index: pd.Index, n_splits: int = 5, min_train: int | None = None
) -> list[tuple[pd.Index, pd.Index]]:
    """Expanding-window walk-forward splits of a time index.

    Yields ``(train_index, test_index)`` pairs with strictly increasing time, so
    parameters are always fit on the past and evaluated on the future --- the
    correct way to estimate out-of-sample performance for a time series.
    """
    n = len(index)
    fold = n // (n_splits + 1)
    if fold == 0:
        raise ValueError("not enough observations for the requested n_splits")
    min_train = min_train or fold
    splits: list[tuple[pd.Index, pd.Index]] = []
    for k in range(1, n_splits + 1):
        train_end = fold * k
        test_end = min(fold * (k + 1), n)
        if train_end < min_train:
            continue
        splits.append((index[:train_end], index[train_end:test_end]))
    return splits
