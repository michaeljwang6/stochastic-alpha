r"""Market-data loaders with on-disk caching.

Free data only, so the whole project is reproducible by anyone who clones it:

* primary source ``yfinance`` (Yahoo Finance);
* fallback ``stooq`` via ``pandas_datareader``.

Downloads are cached to parquet under :data:`stochastic_alpha.config.DATA_DIR`
keyed by the request, so repeated runs and notebook re-executions are fast and
offline-friendly.
"""

from __future__ import annotations

import contextlib
import hashlib

import pandas as pd

from ..config import DATA_DIR

__all__ = ["load_prices"]


def _cache_path(tickers: list[str], start: str, end: str, source: str, field: str):
    key = "|".join([source, field, start, end, ",".join(sorted(tickers))])
    digest = hashlib.sha1(key.encode()).hexdigest()[:16]
    return DATA_DIR / f"prices_{digest}.parquet"


def load_prices(
    tickers: str | list[str],
    start: str,
    end: str,
    *,
    source: str = "yfinance",
    field: str = "Close",
    cache: bool = True,
) -> pd.DataFrame:
    """Load a price panel (dates x tickers) from a free data source.

    Parameters
    ----------
    tickers:
        A ticker or list of tickers.
    start, end:
        ISO date strings ``YYYY-MM-DD``.
    source:
        ``"yfinance"`` (default) or ``"stooq"``.
    field:
        Price field to keep (e.g. ``"Close"``; yfinance auto-adjusts by default).
    cache:
        Read/write a parquet cache under ``DATA_DIR``.

    Returns
    -------
    pandas.DataFrame
        One column per ticker, forward-then-back filled and NA-dropped.
    """
    tickers = [tickers] if isinstance(tickers, str) else list(tickers)
    path = _cache_path(tickers, start, end, source, field)
    if cache and path.exists():
        return pd.read_parquet(path)

    if source == "yfinance":
        prices = _load_yfinance(tickers, start, end, field)
    elif source == "stooq":
        prices = _load_stooq(tickers, start, end, field)
    else:  # pragma: no cover - guard
        raise ValueError(f"unknown source {source!r}")

    prices = prices.sort_index().ffill().dropna(how="all")
    if cache:
        # pyarrow may be missing or the filesystem read-only; caching is best-effort.
        with contextlib.suppress(OSError, ImportError):
            prices.to_parquet(path)
    return prices


def _load_yfinance(tickers: list[str], start: str, end: str, field: str) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    # yfinance returns a column MultiIndex (field, ticker) for multiple tickers.
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw[field].copy()
    else:
        prices = raw[[field]].copy()
        prices.columns = tickers
    return prices


def _load_stooq(tickers: list[str], start: str, end: str, field: str) -> pd.DataFrame:
    from pandas_datareader import data as pdr

    frames = {}
    for t in tickers:
        df = pdr.DataReader(t, "stooq", start=start, end=end)
        frames[t] = df[field]
    return pd.DataFrame(frames)
