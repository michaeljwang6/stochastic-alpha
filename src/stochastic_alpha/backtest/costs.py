r"""Transaction-cost and slippage models.

Costs are the difference between a backtest that looks great and a strategy that
actually makes money. Mean-reversion strategies trade frequently, so their P&L
is especially sensitive to costs --- modelling them is not optional here.

A cost model maps *turnover* (the absolute change in portfolio weights each
period, i.e. the fraction of the book traded) to a return drag for that period.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd


@runtime_checkable
class CostModel(Protocol):
    """Maps per-period turnover to a per-period proportional cost (as a return)."""

    def __call__(self, turnover: pd.Series) -> pd.Series: ...


@dataclass(frozen=True)
class LinearCost:
    """Proportional cost: ``(commission + half-spread slippage) * turnover``.

    Parameters
    ----------
    commission_bps:
        Round-trip-agnostic per-unit-notional commission, in basis points.
    slippage_bps:
        Additional cost per unit notional to model bid/ask and market impact.
    """

    commission_bps: float = 1.0
    slippage_bps: float = 0.5

    @property
    def total_bps(self) -> float:
        return self.commission_bps + self.slippage_bps

    def __call__(self, turnover: pd.Series) -> pd.Series:
        return (self.total_bps / 1e4) * turnover.abs()


@dataclass(frozen=True)
class SquareRootImpact:
    """Nonlinear market-impact cost ``coeff * turnover**1.5`` (extension point).

    A stylised Almgren-style impact model where cost grows faster than linearly
    with trade size. Useful when sizing up; ``coeff`` should be calibrated to
    realised impact for the traded universe.
    """

    coeff_bps: float = 1.0

    def __call__(self, turnover: pd.Series) -> pd.Series:
        return (self.coeff_bps / 1e4) * np.power(turnover.abs(), 1.5)
