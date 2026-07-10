"""Research-grade backtesting: engine, cost models, and performance metrics."""

from .costs import CostModel, LinearCost
from .engine import Backtester, BacktestResult
from .metrics import (
    deflated_sharpe_ratio,
    max_drawdown,
    probabilistic_sharpe_ratio,
    sharpe,
    sortino,
    summary,
)
from .portfolio import signals_to_weights, vol_target

__all__ = [
    "Backtester",
    "BacktestResult",
    "CostModel",
    "LinearCost",
    "sharpe",
    "sortino",
    "max_drawdown",
    "probabilistic_sharpe_ratio",
    "deflated_sharpe_ratio",
    "summary",
    "signals_to_weights",
    "vol_target",
]
