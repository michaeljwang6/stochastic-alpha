#!/usr/bin/env python
"""Generate the research notebooks as .ipynb files.

Notebooks are kept as a build script (not checked-in JSON) so they stay readable
in diffs and never drift from the library API. Run:

    python notebooks/build.py

which writes the ``*.ipynb`` files next to this script. Requires only the
standard library to *generate*; running the notebooks needs the package deps.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(*lines: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _join(lines)}


def code(*lines: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": _join(lines),
    }


def _join(lines: tuple[str, ...]) -> list[str]:
    text = "\n".join(lines)
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]


def notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


NOTEBOOKS: dict[str, list[dict]] = {
    "00_overview.ipynb": [
        md(
            "# stochastic-alpha — overview",
            "",
            "This project applies graduate stochastic-analysis tools (STAT 212) to",
            "markets. Read `docs/theory.md` for derivations. The notebooks are:",
            "",
            "1. **Brownian motion & Itô** — the building blocks.",
            "2. **Ornstein–Uhlenbeck** — the mean-reversion engine + MLE recovery.",
            "3. **Cointegration & pairs backtest** — the flagship strategy, end to end.",
            "4. **Black–Scholes & Heston** — martingale pricing and the vol smile.",
        ),
        code("import stochastic_alpha as sa", "print('version', sa.__version__)"),
    ],
    "01_brownian_and_ito.ipynb": [
        md(
            "# 1. Brownian motion & Itô's lemma",
            "",
            "We simulate standard Brownian motion and geometric Brownian motion, and",
            "check that GBM's log-returns have the variance Itô's lemma predicts.",
        ),
        code(
            "import numpy as np, matplotlib.pyplot as plt",
            "from stochastic_alpha.processes.brownian import "
            "simulate_brownian_motion, simulate_gbm",
        ),
        code(
            "W = simulate_brownian_motion(n_steps=252, n_paths=5, seed=212)",
            "plt.plot(W.T); plt.title('Brownian motion paths'); plt.show()",
        ),
        code(
            "S = simulate_gbm(100, mu=0.08, sigma=0.2, n_steps=252, n_paths=1000, seed=1)",
            "log_ret = np.diff(np.log(S), axis=1)",
            "print('sample var:', log_ret.var(), 'theory sigma^2/252:', 0.2**2/252)",
        ),
        md(
            "The realised variance of daily log-returns matches $\\sigma^2\\,dt$,",
            "confirming the exact log-Euler solution from Itô's lemma.",
        ),
    ],
    "02_ou_mean_reversion.ipynb": [
        md(
            "# 2. Ornstein–Uhlenbeck & mean reversion",
            "",
            "Simulate an OU process, fit it by exact MLE, and confirm we recover the",
            "true parameters and half-life.",
        ),
        code(
            "import numpy as np, matplotlib.pyplot as plt",
            "from stochastic_alpha.processes.ornstein_uhlenbeck import "
            "simulate_ou, fit_ou_mle",
        ),
        code(
            "kappa, theta, sigma, dt = 3.0, 0.0, 0.5, 1/252",
            "path = simulate_ou(0.5, kappa, theta, sigma, n_steps=5000, "
            "T=5000*dt, seed=7)[0]",
            "fit = fit_ou_mle(path, dt=dt)",
            "print(fit)",
            "print('half-life (days):', fit.half_life)",
        ),
        code(
            "plt.plot(path); plt.axhline(theta, color='k', ls='--')",
            "plt.title('OU path reverting to theta'); plt.show()",
        ),
    ],
    "03_cointegration_and_pairs_backtest.ipynb": [
        md(
            "# 3. Cointegration & the pairs backtest (flagship)",
            "",
            "Load free data, screen for cointegrated pairs, and backtest the best one",
            "net of costs. **Requires network access** for the first run (results",
            "are then cached to `data/`).",
        ),
        code(
            "from stochastic_alpha.data import load_prices, get_universe",
            "from stochastic_alpha.signals.pairs import "
            "find_cointegrated_pairs, construct_spread, rolling_zscore",
            "from stochastic_alpha.strategies import PairsMeanReversion",
            "from stochastic_alpha.backtest import Backtester, LinearCost",
        ),
        code(
            "prices = load_prices(get_universe('pairs_demo'), "
            "'2016-01-01', '2023-12-31')",
            "pairs = find_cointegrated_pairs(prices)",
            "pairs[:5]",
        ),
        code(
            "pair = pairs[0]",
            "spread = construct_spread(prices, pair)",
            "title = f'z-score: {pair.asset_y} ~ {pair.asset_x}'",
            "rolling_zscore(spread).plot(title=title)",
        ),
        code(
            "res = PairsMeanReversion(pair).backtest("
            "prices, Backtester(cost_model=LinearCost(1.0, 0.5)), "
            "n_trials=len(prices.columns))",
            "res.equity_curve.plot(title='Net equity curve'); res.metrics",
        ),
        md(
            "Compare `sharpe` with `deflated_sharpe`: the gap is the penalty for",
            "having screened many pairs. A strategy that survives the deflation is",
            "far more credible than one that only looks good on the raw Sharpe.",
        ),
    ],
    "04_black_scholes_and_heston.ipynb": [
        md(
            "# 4. Black–Scholes & Heston",
            "",
            "Price a European option under flat-vol Black–Scholes and stochastic-vol",
            "Heston, and plot the implied-vol smile Heston generates.",
        ),
        code(
            "import numpy as np, matplotlib.pyplot as plt",
            "from stochastic_alpha.pricing.black_scholes import bs_price, implied_vol",
            "from stochastic_alpha.pricing.heston_pricing import heston_mc_price",
            "from stochastic_alpha.processes.heston import HestonParams",
        ),
        code(
            "p = HestonParams(kappa=2.0, theta=0.04, xi=0.3, rho=-0.7, v0=0.04)",
            "strikes = [80, 90, 100, 110, 120]",
            "ivs = []",
            "for K in strikes:",
            "    price, _ = heston_mc_price(100, K, 1.0, 0.03, p, n_paths=200_000, seed=1)",
            "    ivs.append(implied_vol(price, 100, K, 1.0, 0.03))",
            "plt.plot(strikes, ivs, 'o-'); plt.xlabel('strike'); "
            "plt.ylabel('implied vol'); plt.title('Heston-implied smile'); plt.show()",
        ),
    ],
}


def main() -> None:
    for name, cells in NOTEBOOKS.items():
        path = HERE / name
        path.write_text(json.dumps(notebook(cells), indent=1), encoding="utf-8")
        print(f"wrote {path.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
