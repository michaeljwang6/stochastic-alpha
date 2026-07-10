r"""Portfolio construction helpers: turning signals into position weights."""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["signals_to_weights", "vol_target"]


def signals_to_weights(signals: pd.Series, gross_leverage: float = 1.0) -> pd.Series:
    """Scale a raw signal series to a target gross leverage per period.

    A signal of magnitude 1 maps to ``gross_leverage`` of exposure. This keeps
    the book size stable regardless of the raw signal scale.
    """
    return signals * gross_leverage


def vol_target(
    returns: pd.Series,
    target_annual_vol: float = 0.10,
    *,
    window: int = 60,
    periods_per_year: int = 252,
    max_leverage: float = 3.0,
) -> pd.Series:
    r"""Volatility-targeting leverage series.

    Scales exposure inversely to trailing realised volatility so the strategy
    runs near a constant risk budget: :math:`\ell_t = \sigma_{\text{target}} /
    \hat\sigma_t`. The scaling uses a *trailing* window (shifted by one period)
    to avoid look-ahead, and is capped at ``max_leverage``.
    """
    realised = returns.rolling(window).std() * np.sqrt(periods_per_year)
    leverage = (target_annual_vol / realised).shift(1)
    return leverage.clip(upper=max_leverage).fillna(0.0)
