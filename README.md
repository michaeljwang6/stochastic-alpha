# stochastic-alpha

**Stochastic-calculus models applied to financial markets** — a research toolkit
that takes the machinery of a graduate stochastic-analysis course (Brownian
motion, martingales, Itô's lemma, mean-reverting diffusions) and turns it into
two functional, backtestable pillars:

1. **Statistical arbitrage / mean reversion** *(flagship)* — an
   Ornstein–Uhlenbeck + cointegration pipeline with a look-ahead-safe backtester
   that charges realistic transaction costs.
2. **Stochastic-volatility option pricing** *(supporting)* — Black–Scholes via
   risk-neutral (martingale) valuation, plus a Heston Monte-Carlo pricer that
   reproduces the volatility smile.

Built on free, reproducible market data (yfinance / Stooq). The design goal is
*intellectual honesty*: martingale theory says prices are hard to predict, so
the project applies stochastic calculus where it genuinely adds value — spread
mean reversion, derivative pricing, and risk — and **measures** how far a series
departs from unpredictability instead of assuming an edge exists.

> Course lineage: the mathematics follows Harvard's **STAT 212** (stochastic
> analysis / mean-field games). See [`docs/theory.md`](docs/theory.md) for the
> full derivations linking each concept to the code.

---

## Why this is more than a demo

| Concern | How it's handled |
| --- | --- |
| **Look-ahead bias** | Weights are lagged one period before earning returns; z-scores use trailing windows; pair *selection* happens on a training fold only. |
| **Transaction costs** | Pluggable cost models (linear commission + slippage, square-root impact); mean-reversion P&L is reported net. |
| **Overfitting / multiple testing** | Screening many pairs is explicit multiple testing — the [deflated Sharpe ratio](src/stochastic_alpha/backtest/metrics.py) discounts the observed Sharpe for the number of trials. |
| **Out-of-sample** | Expanding-window walk-forward splits (`walk_forward_splits`). |
| **Discretisation bias** | OU and GBM use exact transition/solution sampling, not naive Euler. |
| **Reproducibility** | Seeded RNG throughout; free data cached to parquet; tested on Python 3.10–3.12 in CI. |

---

## The STAT 212 → markets concept map

| Course concept | Where it lives | What it does |
| --- | --- | --- |
| Brownian motion, Itô's lemma | `processes/brownian.py` | Exact GBM simulation from the log solution |
| Linear SDEs, transition densities | `processes/ornstein_uhlenbeck.py` | OU simulation + exact-MLE parameter fit |
| Stationarity / unit roots | `stats/stationarity.py` | ADF test, mean-reversion half-life |
| Cointegration | `stats/cointegration.py` | Engle–Granger + Johansen → tradable spreads |
| Martingales / EMH | `stats/martingale_tests.py` | Variance-ratio & runs tests (predictability) |
| Optimal stopping | `signals/optimal_thresholds.py` | OU entry/exit levels (heuristic + roadmap solver) |
| Risk-neutral pricing, Girsanov, Feynman–Kac | `pricing/black_scholes.py` | Closed-form pricing, greeks, implied vol |
| Coupled/correlated SDEs, CIR | `processes/heston.py`, `pricing/heston_pricing.py` | Stochastic-vol simulation & MC pricing |
| Mean-field games *(roadmap)* | [`docs/roadmap.md`](docs/roadmap.md) | Optimal execution under crowding |

---

## Repository layout

```
src/stochastic_alpha/
├── processes/     # the SDEs: Brownian motion, Ornstein–Uhlenbeck, Heston
├── stats/         # estimation & tests: stationarity, cointegration, martingale
├── signals/       # tradable rules: pair selection, spread z-scores, thresholds
├── pricing/       # derivatives: Black–Scholes, Heston Monte-Carlo
├── backtest/      # engine, cost models, portfolio construction, metrics
├── strategies/    # concrete strategies (pairs mean reversion)
├── data/          # free-data loaders (cached) + asset universes
└── cli.py         # console entry points
scripts/           # thin CLI wrappers (sa-pairs-backtest, sa-heston-demo)
notebooks/         # narrative research notebooks (run notebooks/build.py to generate)
tests/             # pytest suite (OU MLE recovery, parity, no-look-ahead, ...)
docs/              # theory.md (derivations) + roadmap.md (extensions)
```

---

## Quickstart

```bash
# 1. Install (editable) with dev + notebook extras
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev,notebooks]"

# 2. Run the flagship stat-arb backtest (curated 'pairs_demo' universe by default).
#    Selects the pair on a training window, then validates it out-of-sample.
sa-pairs-backtest --start 2016-01-01 --end 2023-12-31
#   ...or a hand-picked pair (Alphabet's two share classes — a textbook cointegration):
sa-pairs-backtest --tickers GOOG GOOGL

# 3. Run the option-pricing demo (Black–Scholes vs Heston, with the vol smile)
sa-heston-demo --spot 100 --maturity 1.0

# 4. Tests
pytest
```

### Library usage

```python
from stochastic_alpha.data import load_prices
from stochastic_alpha.signals.pairs import find_cointegrated_pairs
from stochastic_alpha.strategies import PairsMeanReversion
from stochastic_alpha.backtest import Backtester, LinearCost

prices = load_prices(["GOOG", "GOOGL"], "2016-01-01", "2023-12-31")
pair = find_cointegrated_pairs(prices)[0]              # cointegration + half-life screen
result = PairsMeanReversion(pair).backtest(
    prices, Backtester(cost_model=LinearCost(commission_bps=1.0, slippage_bps=0.5))
)
print(result.metrics)      # sharpe, deflated_sharpe, max_drawdown, turnover, ...
```

---

## The flagship pipeline, in one paragraph

Screen a universe for **cointegrated** pairs (Engle–Granger), keep those whose
spread has a sensible mean-reversion **half-life**, model the spread as an
**Ornstein–Uhlenbeck** process, and trade deviations: go long the spread when its
trailing **z-score** is very negative and short when very positive, closing as it
reverts. Everything is evaluated **net of costs**, **out-of-sample**, and with a
**deflated Sharpe** that accounts for how many pairs were screened.

## Honest limitations

- Daily data and simple cost models — this is a **research skeleton**, not a
  production trading system. Real fills, borrow costs, and corporate actions are
  out of scope.
- Cointegration relationships **break** (regime changes, index reconstitution).
  A regime overlay is on the roadmap; until then, treat screened pairs as
  candidates to validate, not confirmed edges.
- The martingale tests will (correctly) tell you most liquid single names are
  close to unpredictable. That is the point: the edge lives in *relative* value,
  not in forecasting price levels.

See [`docs/roadmap.md`](docs/roadmap.md) for planned extensions, including a
**mean-field-game optimal-execution** module that would exercise the stochastic
control / HJB / mean-field portion of the syllabus.

## References

Øksendal, *SDEs*; Shreve, *Stochastic Calculus for Finance II*; Lo & MacKinlay
(1988); Engle & Granger (1987); Heston (1993); Leung & Li (2015); Bailey &
López de Prado (2014). Full citations in [`docs/theory.md`](docs/theory.md).

## License

MIT — see [LICENSE](LICENSE).
