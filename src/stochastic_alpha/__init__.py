"""stochastic_alpha: stochastic-calculus models applied to financial markets.

A research toolkit built around Harvard STAT 212 material (Brownian motion,
martingales, Ito's lemma, mean-reverting diffusions) organised into two
functional pillars:

1. **Statistical arbitrage / mean reversion** (flagship) --- an
   Ornstein-Uhlenbeck + cointegration pipeline with a research-grade backtester
   that accounts for transaction costs, slippage, and look-ahead bias.
2. **Stochastic-volatility option pricing** (supporting) --- Black-Scholes via
   risk-neutral (martingale) valuation and the Heston model.

The design deliberately separates *processes* (the SDEs), *stats* (estimation
and hypothesis tests), *signals* (tradable rules derived from the models),
*pricing* (derivatives), and *backtest* (evaluation), so each piece can be read,
tested, and cited independently.
"""

from ._version import __version__

__all__ = ["__version__"]
