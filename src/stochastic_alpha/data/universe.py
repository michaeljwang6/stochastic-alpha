r"""Predefined asset universes and hand-picked candidate pairs.

The candidate pairs are chosen for a *fundamental* reason to co-move (same
underlying, same sector, dual-share lines), which makes any statistical
cointegration more likely to be structural rather than spurious --- the right
prior before running the tests in :mod:`stochastic_alpha.stats.cointegration`.
"""

from __future__ import annotations

UNIVERSES: dict[str, list[str]] = {
    # US sector SPDR ETFs --- a classic cross-sectional stat-arb universe.
    "sector_etfs": [
        "XLK",
        "XLF",
        "XLE",
        "XLV",
        "XLI",
        "XLY",
        "XLP",
        "XLU",
        "XLB",
        "XLRE",
        "XLC",
    ],
    # Near-redundant S&P 500 trackers --- should cointegrate very strongly.
    "sp500_trackers": ["SPY", "IVV", "VOO"],
    # Same-commodity ETFs.
    "gold": ["GLD", "IAU"],
    "energy": ["USO", "BNO", "XLE"],
    # Dual-share / close-substitute equities.
    "dual_share": ["GOOG", "GOOGL"],
    "staples_pair": ["KO", "PEP"],
    # Curated default: structurally related names that cointegrate with a
    # tradable (multi-day) half-life on daily data -> good first-run demo.
    "pairs_demo": ["GOOG", "GOOGL", "KO", "PEP"],
}

# Hand-picked pairs with a structural reason to co-move.
CANDIDATE_PAIRS: list[tuple[str, str]] = [
    ("GLD", "IAU"),  # two gold ETFs
    ("SPY", "IVV"),  # two S&P 500 trackers
    ("GOOG", "GOOGL"),  # Alphabet share classes
    ("KO", "PEP"),  # beverage staples
    ("XLK", "XLC"),  # overlapping tech/communications sectors
]


def get_universe(name: str) -> list[str]:
    """Return the tickers for a named universe (raises ``KeyError`` if unknown)."""
    try:
        return list(UNIVERSES[name])
    except KeyError as exc:  # pragma: no cover - trivial
        raise KeyError(
            f"unknown universe {name!r}; choose from {sorted(UNIVERSES)}"
        ) from exc
