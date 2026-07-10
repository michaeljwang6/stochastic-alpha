r"""Performance metrics, including multiple-testing-aware Sharpe adjustments.

The headline number recruiters and PMs read is the Sharpe ratio --- but a raw
Sharpe from a strategy selected out of many candidates is upward biased. This
module therefore provides not just the standard metrics but also:

* the **probabilistic Sharpe ratio** (PSR), the probability the true Sharpe
  exceeds a benchmark given the observed skew and kurtosis; and
* the **deflated Sharpe ratio** (DSR), which discounts the observed Sharpe for
  the number of independent strategy configurations that were tried.

References: Bailey & Lopez de Prado, "The Sharpe Ratio Efficient Frontier"
(2012) and "The Deflated Sharpe Ratio" (2014).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "sharpe",
    "sortino",
    "max_drawdown",
    "annualised_return",
    "annualised_vol",
    "turnover_stats",
    "probabilistic_sharpe_ratio",
    "deflated_sharpe_ratio",
    "summary",
]


def annualised_return(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Geometric annualised return."""
    r = returns.dropna()
    if r.empty:
        return float("nan")
    growth = float((1.0 + r).prod())
    years = len(r) / periods_per_year
    if years <= 0 or growth <= 0:
        return float("nan")
    return growth ** (1.0 / years) - 1.0


def annualised_vol(returns: pd.Series, periods_per_year: int = 252) -> float:
    return float(returns.dropna().std(ddof=1) * np.sqrt(periods_per_year))


def sharpe(returns: pd.Series, periods_per_year: int = 252, rf: float = 0.0) -> float:
    """Annualised Sharpe ratio (excess of a per-period risk-free rate ``rf``)."""
    r = returns.dropna() - rf
    sd = r.std(ddof=1)
    if sd == 0 or np.isnan(sd):
        return float("nan")
    return float(r.mean() / sd * np.sqrt(periods_per_year))


def sortino(returns: pd.Series, periods_per_year: int = 252, rf: float = 0.0) -> float:
    """Annualised Sortino ratio (downside-deviation denominator)."""
    r = returns.dropna() - rf
    downside = r[r < 0]
    dd = np.sqrt(np.mean(downside**2)) if len(downside) else 0.0
    if dd == 0 or np.isnan(dd):
        return float("nan")
    return float(r.mean() / dd * np.sqrt(periods_per_year))


def max_drawdown(returns: pd.Series) -> float:
    """Maximum peak-to-trough drawdown of the compounded equity curve (<= 0)."""
    equity = (1.0 + returns.dropna()).cumprod()
    if equity.empty:
        return float("nan")
    running_max = equity.cummax()
    return float((equity / running_max - 1.0).min())


def turnover_stats(turnover: pd.Series, periods_per_year: int = 252) -> float:
    """Annualised average turnover (fraction of book traded per year)."""
    return float(turnover.dropna().mean() * periods_per_year)


def _sr_per_period(returns: pd.Series) -> float:
    r = returns.dropna()
    sd = r.std(ddof=1)
    if sd == 0 or np.isnan(sd):
        return float("nan")
    return float(r.mean() / sd)


def probabilistic_sharpe_ratio(returns: pd.Series, benchmark_sr: float = 0.0) -> float:
    r"""Probability that the true (per-period) Sharpe exceeds ``benchmark_sr``.

    .. math::

        \mathrm{PSR} = \Phi\!\left(
            \frac{(\hat{SR} - SR^{*})\sqrt{n-1}}
                 {\sqrt{1 - \hat\gamma_3 \hat{SR} + \tfrac{\hat\gamma_4 - 1}{4}\hat{SR}^2}}
        \right),

    where :math:`\hat\gamma_3, \hat\gamma_4` are the skew and kurtosis of returns.
    ``benchmark_sr`` is expressed per period (use the same frequency as ``returns``).
    """
    from scipy.stats import kurtosis, norm, skew

    r = returns.dropna()
    n = len(r)
    if n < 3:
        return float("nan")
    sr = _sr_per_period(r)
    g3 = float(skew(r))
    g4 = float(kurtosis(r, fisher=False))  # non-excess kurtosis
    denom = np.sqrt(1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr**2)
    if denom <= 0:
        return float("nan")
    return float(norm.cdf((sr - benchmark_sr) * np.sqrt(n - 1) / denom))


def deflated_sharpe_ratio(
    returns: pd.Series, n_trials: int, *, trial_sr_std: float | None = None
) -> float:
    r"""Deflated Sharpe ratio: PSR against the Sharpe expected from selection alone.

    When ``n_trials`` independent configurations are tested, the best observed
    Sharpe is inflated. The benchmark is the *expected maximum* Sharpe under the
    null of zero true skill,

    .. math::

        SR^{*} = \sqrt{V}\left[(1-\gamma)\Phi^{-1}\!\Big(1-\tfrac1N\Big)
                 + \gamma\,\Phi^{-1}\!\Big(1-\tfrac{1}{N e}\Big)\right],

    with :math:`\gamma` the Euler-Mascheroni constant and :math:`V` the variance
    of the trial Sharpe ratios. The DSR is the PSR taken against this benchmark;
    values above ~0.95 survive the multiple-testing correction.

    Parameters
    ----------
    n_trials:
        Number of independent strategy configurations tried (e.g. pairs screened
        times parameter combinations).
    trial_sr_std:
        Std dev of per-period Sharpe across trials. If ``None``, a conservative
        proxy of ``1/sqrt(n-1)`` (the SE of a single Sharpe) is used.
    """
    from scipy.stats import norm

    r = returns.dropna()
    n = len(r)
    if n < 3 or n_trials < 1:
        return float("nan")

    v = trial_sr_std**2 if trial_sr_std is not None else 1.0 / (n - 1)
    euler_gamma = 0.5772156649015329
    n_eff = max(n_trials, 2)
    expected_max_sr = np.sqrt(v) * (
        (1.0 - euler_gamma) * norm.ppf(1.0 - 1.0 / n_eff)
        + euler_gamma * norm.ppf(1.0 - 1.0 / (n_eff * np.e))
    )
    return probabilistic_sharpe_ratio(r, benchmark_sr=float(expected_max_sr))


def summary(
    returns: pd.Series,
    turnover: pd.Series | None = None,
    *,
    periods_per_year: int = 252,
    n_trials: int = 1,
) -> dict[str, float]:
    """Bundle the key metrics into a dictionary for reporting."""
    out: dict[str, float] = {
        "annualised_return": annualised_return(returns, periods_per_year),
        "annualised_vol": annualised_vol(returns, periods_per_year),
        "sharpe": sharpe(returns, periods_per_year),
        "sortino": sortino(returns, periods_per_year),
        "max_drawdown": max_drawdown(returns),
        "probabilistic_sharpe": probabilistic_sharpe_ratio(returns),
    }
    if n_trials > 1:
        out["deflated_sharpe"] = deflated_sharpe_ratio(returns, n_trials)
    if turnover is not None:
        out["annual_turnover"] = turnover_stats(turnover, periods_per_year)
    return out
