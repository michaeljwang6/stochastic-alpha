"""Concrete trading strategies wiring signals to the backtester."""

from .base import Strategy
from .pairs_mean_reversion import PairsMeanReversion

__all__ = ["Strategy", "PairsMeanReversion"]
