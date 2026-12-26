"""Scenario ranges from the retrieved continuations.

By default the scenario range of a forecast hour is the lowest and highest retrieved continuation (the full
envelope). ``scenario_coverage`` in (0, 1) narrows it to the central weighted quantiles of the continuations, using the
same continuations and similarity weights as the point forecast: for coverage c the bounds are the (1 - c) / 2 and
(1 + c) / 2 weighted quantiles (the smallest continuation whose cumulative weight reaches the level).

Both are descriptions of the spread of similar past situations. They are not calibrated prediction intervals: a
coverage of 0.8 does not mean that 80 % of future values fall inside the range. The point forecast is the weighted
mean of the continuations, so a narrow range need not contain it (with a target resolution the range is widened to
contain the constrained point, see crepe.resolution.quantize_band).
"""
from __future__ import annotations

import numpy as np

__all__ = ['validate_scenario_coverage', 'weighted_scenario_bounds']


def validate_scenario_coverage(coverage) -> float:
    """``coverage`` as a float in (0, 1]; ValueError otherwise."""
    coverage = float(coverage)
    if not np.isfinite(coverage) or not 0 < coverage <= 1:
        raise ValueError('scenario_coverage must be in (0, 1]')
    return coverage


def weighted_scenario_bounds(members, weights, coverage):
    """Central weighted quantiles of ``members`` (continuations x hours) with ``weights`` (one per continuation).
    Returns (low, high), each one value per hour; NaN for an hour with no finite member of positive weight.
    Not a calibrated prediction interval."""
    coverage = validate_scenario_coverage(coverage)
    x = np.asarray(members, float)
    w = np.asarray(weights, float)
    if x.ndim != 2 or len(x) != len(w):
        raise ValueError('scenario member/weight mismatch')
    result = np.full((2, x.shape[1]), np.nan)
    for h in range(x.shape[1]):
        valid = np.isfinite(x[:, h]) & np.isfinite(w) & (w > 0)
        if not valid.any():
            continue
        vals, mass = x[valid, h], w[valid]
        order = np.argsort(vals, kind='stable')
        vals, mass = vals[order], mass[order]
        cdf = np.cumsum(mass) / mass.sum()
        for i, q in enumerate(((1 - coverage) / 2, (1 + coverage) / 2)):
            result[i, h] = vals[min(np.searchsorted(cdf, q), len(vals) - 1)]
    return result[0], result[1]
