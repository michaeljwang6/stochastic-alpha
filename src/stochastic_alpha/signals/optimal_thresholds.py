r"""Optimal entry/exit thresholds for an OU spread (optimal-stopping view).

The z-score bands in :mod:`stochastic_alpha.signals.pairs` are a practical
heuristic. The *optimal* levels come from an optimal-stopping problem for the OU
process: choose an entry level :math:`b` and a liquidation level :math:`a` to
maximise expected discounted profit net of transaction cost :math:`c`. This
reduces to a free-boundary (variational-inequality) problem whose value function
is built from the increasing/decreasing solutions of the OU generator ODE

.. math::

    \tfrac{1}{2}\sigma^2 f''(x) + \kappa(\theta - x) f'(x) - \rho f(x) = 0,

which are confluent hypergeometric functions. The optimal boundaries satisfy the
smooth-fit (:math:`C^1`) conditions at :math:`a` and :math:`b`.

Reference: Leung & Li, *Optimal Mean Reversion Trading* (World Scientific, 2015).

STAT 212 hooks: infinitesimal generators, optimal stopping, martingale
verification arguments, and smooth-fit conditions.
"""

from __future__ import annotations

from ..processes.ornstein_uhlenbeck import OUParams

__all__ = ["suggest_zscore_bands", "optimal_levels_free_boundary"]


def suggest_zscore_bands(params: OUParams, cost_bps: float = 1.0) -> tuple[float, float]:
    r"""Heuristic entry/exit z-score bands from fitted OU parameters.

    A serviceable rule of thumb until the full free-boundary solver
    (:func:`optimal_levels_free_boundary`) is implemented: enter around
    :math:`\pm 2\sigma`, widening slightly with transaction cost so that the
    expected reversion comfortably covers the round-trip cost; exit near the
    mean. Returned as ``(entry_z, exit_z)`` in units of the stationary
    standard deviation.
    """
    # Widen entry as costs rise (cost measured in stationary-sigma units).
    cost_in_sigma = (cost_bps / 1e4) / max(params.stationary_std, 1e-12)
    entry_z = 2.0 + min(1.0, 5.0 * cost_in_sigma)
    exit_z = 0.5
    return entry_z, exit_z


def optimal_levels_free_boundary(
    params: OUParams, cost_bps: float = 1.0, discount_rate: float = 0.0
) -> tuple[float, float]:  # pragma: no cover - intentional extension point
    """Solve the OU optimal double-stopping problem for exact entry/exit levels.

    Not yet implemented. The intended approach:

    1. Build the fundamental solutions ``F`` and ``G`` of the OU generator ODE
       (confluent hypergeometric / Kummer functions).
    2. Solve the optimal *liquidation* problem to get the exit level ``a`` via
       smooth fit.
    3. Solve the optimal *entry* problem given the liquidation value to get the
       entry level ``b``, again via smooth fit.

    See Leung & Li (2015), Chapters 2-3.
    """
    raise NotImplementedError(
        "Free-boundary optimal-stopping solver is a planned extension; "
        "use suggest_zscore_bands() for now (see docs/roadmap.md)."
    )
