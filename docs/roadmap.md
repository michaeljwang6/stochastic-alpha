# Roadmap

The skeleton is functional end-to-end; these are the extensions that deepen the
STAT 212 coverage and turn it into a portfolio-grade research repo. Roughly in
order of value-per-effort.

## Near-term (strengthen the flagship)

- **Kalman-filtered dynamic hedge ratio.** Replace the static OLS $\beta$ with a
  state-space model so the hedge ratio adapts as the relationship drifts. Ties
  in filtering theory; usually the single biggest live-performance improvement.
- **Optimal entry/exit via optimal stopping.** Implement
  `signals/optimal_thresholds.optimal_levels_free_boundary` — solve the OU
  double-stopping free-boundary problem (Leung & Li 2015) to replace the
  heuristic z-score bands. Directly uses generators, optimal stopping, and
  smooth-fit conditions from the course.
- **Johansen basket trading.** Extend `strategies/` beyond pairs to trade the
  leading cointegrating eigenvector of a basket (already exposed by
  `stats.cointegration.johansen`).
- **Regime overlay.** A 2-state Hidden Markov / Markov-switching model on the
  spread to disable trading when cointegration breaks down (structural breaks).

## Options module

- **Heston characteristic-function pricer.** Implement the Heston (1993)
  semi-analytic formula (or Carr–Madan FFT) so a whole surface prices in
  milliseconds; then implement `pricing.heston_pricing.calibrate_heston`.
- **Local-vol / SABR** comparison for the smile.
- **Greeks-based delta-hedging backtest** to show P&L attribution
  (theta vs. gamma vs. vega), a clean application of Itô.

## Mean-field games (advanced, ties to the rest of the syllabus)

The course's mean-field game material has a natural home here as a second
flagship: **optimal execution under crowding**. A single trader's
Almgren–Chriss problem becomes a *game* when many agents liquidate correlated
positions and collectively move the price. In the mean-field limit this is a
coupled **HJB + Fokker–Planck** system (or an FBSDE); the equilibrium trading
rate depends on the distribution of everyone else's inventory.

- Implement the single-agent Almgren–Chriss optimal-execution baseline first.
- Add the mean-field equilibrium (Cardaliaguet–Lehalle style) and show how
  crowding widens execution cost.
- Backtest execution schedules against intraday data.

This module would exercise stochastic control, HJB equations, and mean-field
games — the deepest part of the syllabus — and is a strong differentiator on a
quant résumé.

## Engineering / infrastructure

- Vectorise `simulate_ou` across the time axis where possible; add a Numba path.
- Add `hypothesis` property-based tests (e.g. put–call parity for random inputs).
- Package data snapshots as fixtures so CI backtests run fully offline.
- Add a small Streamlit dashboard (screen pairs, view spreads, run backtests).
