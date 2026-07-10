r"""Pairs mean-reversion strategy (the flagship).

Ties the pieces together: a cointegrated :class:`~stochastic_alpha.signals.pairs.Pair`
defines the hedge ratio, the z-score band generates a long/short/flat position on
the spread, and that position is mapped to dollar weights on the two legs.

The two legs are sized so that the *gross* exposure equals ``gross_leverage``,
with the short leg scaled by the hedge ratio ``beta`` --- i.e. long the spread
means ``+1`` unit of ``y`` against ``-beta`` units of ``x``, normalised by
``1 + |beta|``.
"""

from __future__ import annotations

import pandas as pd

from ..signals.pairs import Pair, construct_spread, zscore_signals
from .base import Strategy

__all__ = ["PairsMeanReversion"]


class PairsMeanReversion(Strategy):
    """Trade a single cointegrated pair on its z-scored spread."""

    def __init__(
        self,
        pair: Pair,
        *,
        entry: float = 2.0,
        exit: float = 0.5,
        window: int = 60,
        gross_leverage: float = 1.0,
        use_log: bool = True,
    ) -> None:
        self.pair = pair
        self.entry = entry
        self.exit = exit
        self.window = window
        self.gross_leverage = gross_leverage
        self.use_log = use_log
        self.name = f"pairs_{pair.asset_y}_{pair.asset_x}"

    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        spread = construct_spread(prices, self.pair, use_log=self.use_log)
        position = zscore_signals(spread, self.entry, self.exit, self.window)

        beta = self.pair.hedge_ratio
        norm = 1.0 + abs(beta)
        scale = self.gross_leverage / norm

        weights = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
        weights[self.pair.asset_y] = position * scale
        weights[self.pair.asset_x] = -position * beta * scale
        return weights
