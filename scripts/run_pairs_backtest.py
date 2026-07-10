#!/usr/bin/env python
"""End-to-end demo of the flagship stat-arb pipeline.

Loads a universe of free daily prices, screens for cointegrated pairs, backtests
the strongest one with realistic costs, and prints the performance summary. This
is a thin wrapper around :func:`stochastic_alpha.cli.pairs_backtest_main`; after
``pip install -e .`` you can equivalently run ``sa-pairs-backtest``.

Examples
--------
    python scripts/run_pairs_backtest.py --universe sp500_trackers
    python scripts/run_pairs_backtest.py --tickers GLD IAU --entry 1.5
"""

from __future__ import annotations

from stochastic_alpha.cli import pairs_backtest_main

if __name__ == "__main__":
    raise SystemExit(pairs_backtest_main())
