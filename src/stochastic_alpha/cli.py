"""Command-line entry points.

These back the ``sa-pairs-backtest`` / ``sa-heston-demo`` console scripts
declared in ``pyproject.toml`` and are also called by the thin wrappers in
``scripts/``. Keeping the logic here (rather than in the scripts) makes it
importable and testable.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from .backtest.costs import LinearCost
from .backtest.engine import Backtester
from .backtest.metrics import summary
from .config import (
    DEFAULT_COST_BPS,
    DEFAULT_ENTRY_Z,
    DEFAULT_EXIT_Z,
    DEFAULT_SLIPPAGE_BPS,
    DEFAULT_ZSCORE_WINDOW,
)
from .data.loaders import load_prices
from .data.universe import get_universe
from .pricing.black_scholes import bs_price, implied_vol
from .pricing.heston_pricing import heston_mc_price
from .processes.heston import HestonParams
from .signals.pairs import find_cointegrated_pairs
from .strategies.pairs_mean_reversion import PairsMeanReversion


# ---------------------------------------------------------------------------
# Pairs backtest
# ---------------------------------------------------------------------------
def _pairs_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run the stat-arb pairs backtest.")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--universe", default="pairs_demo", help="named universe")
    src.add_argument("--tickers", nargs="+", help="explicit list of tickers")
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--end", default="2024-12-31")
    p.add_argument("--entry", type=float, default=DEFAULT_ENTRY_Z)
    p.add_argument("--exit", type=float, default=DEFAULT_EXIT_Z)
    p.add_argument("--window", type=int, default=DEFAULT_ZSCORE_WINDOW)
    p.add_argument("--cost-bps", type=float, default=DEFAULT_COST_BPS)
    p.add_argument("--slippage-bps", type=float, default=DEFAULT_SLIPPAGE_BPS)
    p.add_argument(
        "--pvalue", type=float, default=0.05, help="cointegration p-value cutoff"
    )
    p.add_argument(
        "--min-half-life",
        type=float,
        default=1.0,
        help="minimum spread half-life in days (daily data can't trade faster)",
    )
    p.add_argument("--max-half-life", type=float, default=252.0)
    p.add_argument(
        "--train-frac",
        type=float,
        default=0.7,
        help="fraction of history used to select the pair (rest is out-of-sample)",
    )
    return p


def pairs_backtest_main(argv: Sequence[str] | None = None) -> int:
    args = _pairs_parser().parse_args(argv)
    tickers = args.tickers or get_universe(args.universe)

    print(f"Loading {len(tickers)} tickers: {', '.join(tickers)}")
    prices = load_prices(tickers, args.start, args.end)
    print(f"Loaded {len(prices)} rows: {prices.index.min()} -> {prices.index.max()}\n")

    # Train/test split: select the pair (cointegration + hedge ratio) on the
    # training window only, then validate it out-of-sample on the held-out tail.
    cutoff = int(len(prices) * args.train_frac)
    if cutoff < 120 or len(prices) - cutoff < 60:
        print("Not enough data to screen and validate out-of-sample; widen the dates.")
        return 1
    train = prices.iloc[:cutoff]
    test_index = prices.index[cutoff:]

    pairs = find_cointegrated_pairs(
        train,
        pvalue_threshold=args.pvalue,
        min_half_life=args.min_half_life,
        max_half_life=args.max_half_life,
    )
    if not pairs:
        print(
            "No cointegrated pairs found in the training window. Try a different "
            "universe, a looser --pvalue, or a smaller --min-half-life (note: "
            "sub-daily half-lives, e.g. index trackers, are untradeable on daily data)."
        )
        return 1

    tr_lo, tr_hi = train.index.min().date(), train.index.max().date()
    print(f"Cointegrated pairs (selected on training window {tr_lo} -> {tr_hi}):")
    for pair in pairs[:10]:
        print(
            f"  {pair.asset_y:>6} ~ {pair.asset_x:<6}  beta={pair.hedge_ratio:6.3f}  "
            f"p={pair.pvalue:.4f}  half-life={pair.half_life:5.1f}d"
        )

    best = pairs[0]
    n_trials = len(tickers) * (len(tickers) - 1) // 2
    print(f"\nSelected pair: {best.asset_y} ~ {best.asset_x} (hedge ratio fit on training)")

    strategy = PairsMeanReversion(
        best, entry=args.entry, exit=args.exit, window=args.window
    )
    backtester = Backtester(cost_model=LinearCost(args.cost_bps, args.slippage_bps))
    result = strategy.backtest(prices, backtester, n_trials=n_trials)

    oos_metrics = summary(
        result.returns.loc[test_index],
        turnover=result.turnover.loc[test_index],
        n_trials=n_trials,
    )

    def _report(title: str, metrics: dict[str, float]) -> None:
        print(f"\n{title}:")
        for k, v in metrics.items():
            print(f"  {k:>22}: {v:,.4f}")

    _report("Full-sample performance (net of costs)", result.metrics)
    oos_lo, oos_hi = test_index.min().date(), test_index.max().date()
    _report(f"Out-of-sample performance ({oos_lo} -> {oos_hi})", oos_metrics)
    return 0


# ---------------------------------------------------------------------------
# Heston / option-pricing demo
# ---------------------------------------------------------------------------
def _heston_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Black-Scholes vs Heston pricing demo.")
    p.add_argument("--spot", type=float, default=100.0)
    p.add_argument("--maturity", type=float, default=1.0)
    p.add_argument("--rate", type=float, default=0.03)
    p.add_argument("--paths", type=int, default=100_000)
    return p


def heston_demo_main(argv: Sequence[str] | None = None) -> int:
    args = _heston_parser().parse_args(argv)
    params = HestonParams(kappa=2.0, theta=0.04, xi=0.3, rho=-0.7, v0=0.04)
    print(f"Feller condition satisfied: {params.feller_satisfied}")

    bs_vol = params.theta**0.5
    bs = bs_price(args.spot, args.spot, args.maturity, args.rate, bs_vol)
    print(f"\nBlack-Scholes ATM call (sigma={bs_vol:.2%}): {bs:.4f}")

    print("\nHeston Monte-Carlo prices and implied vols:")
    print(f"  {'strike':>8} {'price':>10} {'std_err':>9} {'implied_vol':>12}")
    for k in [80, 90, 100, 110, 120]:
        price, se = heston_mc_price(
            args.spot,
            k,
            args.maturity,
            args.rate,
            params,
            n_paths=args.paths,
            seed=212,
        )
        iv = implied_vol(price, args.spot, k, args.maturity, args.rate)
        print(f"  {k:>8.0f} {price:>10.4f} {se:>9.4f} {iv:>12.2%}")

    print("\nThe implied-vol smile is exactly what flat-vol Black-Scholes cannot")
    print("produce. Full surface calibration is a roadmap item (docs/roadmap.md).")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pairs_backtest_main())
