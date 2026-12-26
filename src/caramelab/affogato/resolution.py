"""Target measurement resolution: forecasts on a grid of increments (whole counts, 0.1, 0.001, ...) without rounding bias.

A continuous forecast is a conditional expectation and stays available. When a resolution ``q`` is set, the
resolution-constrained forecast is built from it in whole increments ("units", integers internally):

1. Daily targets. The day's continuous total is turned into a whole number of units. ``'horizon'`` (default) rounds the
   running total over the forecast days, so the total of any first k days is within half a unit of the continuous
   total and a day's target never depends on later days (a 24 h and a 168 h request agree on day 1). ``'day'`` rounds
   each day on its own (each day within half a unit, errors can accumulate over days).
2. Hourly allocation. The day's units are allocated to its hours by a constrained discrete allocation that sums exactly
   to the target and respects the bounds:
   - squared distortion (``allocation='shape'``): minimise sum_h (n_h - x_h)^2, i.e. stay as close as possible to the
     continuous hourly forecast x. This is largest-remainder allocation generalised to bounds; every hour ends within
     one unit of x.
   - analogue distribution (``allocation='analogue'``, Crepe): minimise the expected absolute deviation from a
     weighted set of past continuations, sum_h sum_k w_k |n_h - a_kh|. The solution is the same weighted quantile level
     of the past days at every hour, chosen so the hours add up to the target; it keeps the past days' zero / non-zero
     and timing pattern instead of spreading the mean.
   Exact ties are broken towards hours with the larger continuous value, then by a fixed low-discrepancy order of the
   hours, so a flat forecast of 0.6 a hour gives 14 units spread over the day (not 24, and not the first 14 hours).
3. ``'nearest'`` (independent rounding of each hour) and ``'stream'`` (running-total rounding over all forecast hours)
   are kept for comparison only.

Constraint priority when not everything can hold: the grid and the bounds are hard; the daily target is clipped to what
the bounds allow (sum of hourly lower bounds .. sum of upper bounds); the running total over days comes last.
"""
from __future__ import annotations

import math

import numpy as np

METHODS = ('horizon', 'day', 'stream', 'nearest')
ALLOCATIONS = ('shape', 'analogue')
_PHI = (math.sqrt(5) - 1) / 2
SPREAD = (np.arange(24) * _PHI) % 1.0          # tie order: low-discrepancy sequence over the hours
_CANDIDATES = sorted({round(m * 10.0 ** e, 12) for e in range(3, -7, -1) for m in (5, 2.5, 2, 1)}, reverse=True)


def check_resolution(resolution, lower=0.0, upper=None):
    """Validate a resolution and bounds. Returns a list of error strings (empty when valid)."""
    err = []
    if resolution is not None and resolution != 'auto':
        if isinstance(resolution, bool) or not isinstance(resolution, (int, float)) or not math.isfinite(resolution) \
                or resolution <= 0:
            err.append("resolution must be None, 'auto' or a positive number")
    if isinstance(lower, bool) or not isinstance(lower, (int, float)) or not math.isfinite(lower) or lower < 0:
        err.append('lower_bound must be a finite number >= 0')
    if upper is not None:
        if isinstance(upper, bool) or not isinstance(upper, (int, float)) or not math.isfinite(upper):
            err.append('upper_bound must be None or a finite number')
        elif isinstance(lower, (int, float)) and upper < lower:
            err.append('upper_bound must be >= lower_bound')
    if not err and isinstance(resolution, (int, float)) and not isinstance(resolution, bool):
        lo, hi = unit_bounds(resolution, lower, upper)
        if hi is not None and hi < lo:
            err.append(f'no multiple of resolution {resolution} lies between lower_bound and upper_bound')
    return err


def infer_resolution(values, tol=1e-6, min_values=10):
    """Largest common increment of the observed values among 5, 2.5, 2 and 1 times a power of ten (1e-6 .. 5000).
    A value is on the grid when it is within a relative ``tol`` of a multiple (at most 0.01 increments), so values
    stored in single precision (0.09100001 for 0.091) still count. Returns None when it cannot be told (fewer than
    ``min_values`` non-zero values, or no candidate fits)."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v) & (v != 0)]
    if len(v) < min_values:
        return None
    for q in _CANDIDATES:
        u = v / q
        if np.all(np.abs(u - np.round(u)) <= np.minimum(0.01, tol * np.maximum(1.0, np.abs(u)))):
            return float(q)
    return None


def unit_bounds(q, lower=0.0, upper=None):
    lo = int(math.ceil(lower / q - 1e-9))
    hi = None if upper is None else int(math.floor(upper / q + 1e-9))
    return lo, hi


def to_values(units, q):
    """Integer units -> float64 values on the grid (rounded so 3 * 0.1 prints as 0.3)."""
    dec = max(0, int(math.ceil(-math.log10(q))) + 6)
    return np.round(np.asarray(units, float) * q, dec)


def _round_half_up(z):
    return np.floor(np.asarray(z, float) + 0.5).astype(np.int64)


def daily_targets(totals, method='horizon'):
    """Whole-unit daily targets from continuous daily totals (in units). NaN days are skipped (target -1)."""
    t = np.asarray(totals, float)
    out = np.full(len(t), -1, np.int64)
    ok = np.isfinite(t)
    if method == 'day':
        out[ok] = _round_half_up(t[ok])
    else:
        c = _round_half_up(np.cumsum(t[ok]))
        out[ok] = np.diff(np.concatenate([[0], c]))
    return out


def _order(cost, x, n):
    """Indices sorted by cost, then larger remaining continuous value, then the fixed spread order."""
    return np.lexsort((SPREAD[:len(cost)], -(x - n), np.round(cost, 9)))


def allocate_shape(x, T, L, U):
    """argmin sum (n - x)^2  s.t.  sum n = T, L <= n <= U (integers). x, L, U: arrays over the hours (units)."""
    x = np.asarray(x, float)
    L = np.asarray(L, np.int64)
    U = np.asarray(U, np.int64)
    T = int(min(max(T, L.sum()), U.sum()))

    def n_at(lam):                                    # units whose marginal cost 2(n - x) + 1 is below lam
        return np.clip(np.ceil(x + (lam - 1) / 2 - 1e-12), L, U).astype(np.int64)
    lo, hi = -2.0 * (np.abs(x).max() + U.max() + 2) - 1, 2.0 * (np.abs(x).max() + U.max() + 2) + 1
    for _ in range(80):
        mid = (lo + hi) / 2
        if n_at(mid).sum() <= T:
            lo = mid
        else:
            hi = mid
    n = n_at(lo)
    R = T - int(n.sum())
    while R > 0:
        free = np.flatnonzero(n < U)
        cost = 2 * (n[free] - x[free]) + 1
        pick = free[_order(cost, x[free], n[free])[:R]]
        n[pick] += 1
        R -= len(pick)
    return n


def allocate_analogue(x, T, L, U, members, weights):
    """argmin sum_h sum_k w_k |n_h - a_kh|  s.t.  sum n = T, L <= n <= U. members: (K, hours) in units (rounded to
    whole units), weights: (K,) summing to 1. Equal-cost units are shared out by ``allocate_shape``."""
    a = np.clip(np.round(np.asarray(members, float)).astype(np.int64), L, U)
    w = np.asarray(weights, float)
    w = w / w.sum()
    order = np.argsort(a, axis=0, kind='stable')
    v = np.take_along_axis(a, order, 0)                       # sorted member values per hour
    c = np.cumsum(w[order], axis=0)                           # weighted CDF at those values
    T = int(min(max(T, L.sum()), U.sum()))

    def n_at(tau):                                            # per-hour weighted tau-quantile
        j = np.minimum((c < tau - 1e-12).sum(0), len(w) - 1)
        return v[j, np.arange(v.shape[1])]
    levels = np.unique(np.concatenate([[1e-9], c.ravel(), [1.0]]))
    tot = np.array([n_at(t).sum() for t in levels])
    k = np.searchsorted(tot, T, side='right') - 1             # last level with total <= T
    if k < 0:                                                 # even the lowest past values exceed the target
        return allocate_shape(x, T, L, n_at(levels[0]))
    lo_n = n_at(levels[k])
    if tot[k] == T or k == len(levels) - 1:
        return lo_n if tot[k] == T else allocate_shape(x, T, lo_n, U)
    hi_n = n_at(levels[k + 1])                                # units in between all cost the same
    return allocate_shape(x, T, lo_n, hi_n)


def quantize_days(X, q, method='horizon', allocation='shape', valid=None, lower=0.0, upper=None,
                  members=None, weights=None):
    """Resolution-constrained daily profiles.

    X: (days, 24) continuous forecasts, consecutive forecast days in lead order (NaN rows: no forecast, left NaN).
    valid: (days, 24) bool, False for clock hours that do not exist (left at 0). members / weights: per day a (K, 24)
    array of past continuations and their (K,) weights, or None (``allocation='analogue'`` only; days without members
    use the shape allocation). Returns (values (days, 24) float64, info dict with continuous totals, targets and the
    reconciliation gap in units)."""
    X = np.asarray(X, float)
    D = len(X)
    valid = np.ones_like(X, bool) if valid is None else np.asarray(valid, bool)
    lo_u, hi_u = unit_bounds(q, lower, upper)
    big = np.iinfo(np.int64).max // 64
    xc = np.clip(X, lower, np.inf if upper is None else upper)
    xu = np.where(valid, xc / q, 0.0)
    out = np.full_like(X, np.nan)
    rows = np.isfinite(xu).all(1)
    tot = np.where(rows, xu.sum(1), np.nan)
    if method == 'nearest':
        n = np.clip(_round_half_up(np.where(rows[:, None], xu, 0)), lo_u, big if hi_u is None else hi_u)
        n = np.where(valid, n, 0)
        out[rows] = to_values(n[rows], q)
        return out, dict(total=tot, target=np.where(rows, n.sum(1), -1), gap=np.zeros(D, np.int64))
    if method == 'stream':
        s = np.cumsum(np.where(rows[:, None] & valid, xu, 0).ravel())
        r = _round_half_up(s)
        n = np.diff(np.concatenate([[0], r])).reshape(D, 24)
        n = np.clip(n, lo_u, big if hi_u is None else hi_u)
        n = np.where(valid, n, 0)
        out[rows] = to_values(n[rows], q)
        return out, dict(total=tot, target=np.where(rows, n.sum(1), -1), gap=np.zeros(D, np.int64))
    if method not in ('horizon', 'day'):
        raise ValueError(f'unknown method {method!r}; choose from {METHODS}')
    if allocation not in ALLOCATIONS:
        raise ValueError(f'unknown allocation {allocation!r}; choose from {ALLOCATIONS}')
    T = daily_targets(tot, method)
    gap = np.zeros(D, np.int64)
    for d in np.flatnonzero(rows):
        L = np.where(valid[d], lo_u, 0)
        U = np.where(valid[d], big if hi_u is None else hi_u, 0)
        if allocation == 'analogue' and members is not None and members[d] is not None and weights[d] is not None:
            A = np.where(valid[d], np.clip(np.asarray(members[d], float), lower,
                                            np.inf if upper is None else upper) / q, 0.0)
            n = allocate_analogue(xu[d], T[d], L, U, A, weights[d])
        else:
            n = allocate_shape(xu[d], T[d], L, U)
        gap[d] = int(n.sum()) - int(T[d])
        out[d] = to_values(n, q)
    return out, dict(total=tot, target=T, gap=gap)


def quantize_band(low, high, point, q, lower=0.0, upper=None):
    """Scenario range on the grid: low rounded down, high rounded up, both widened to contain the constrained point."""
    lo = np.floor(np.asarray(low, float) / q + 1e-9) * q
    hi = np.ceil(np.asarray(high, float) / q - 1e-9) * q
    p = np.asarray(point, float)
    lo, hi = np.fmin(lo, p), np.fmax(hi, p)
    lo = np.clip(lo, lower, np.inf if upper is None else upper)
    hi = np.clip(hi, lower, np.inf if upper is None else upper)
    return to_values(np.round(lo / q), q), to_values(np.round(hi / q), q)


def quantize_quantiles(Q, q, lower=0.0, upper=None):
    """Quantiles (rows: items, columns: increasing levels) to the nearest grid value, kept in order."""
    Q = np.asarray(Q, float)
    n = np.round(Q / q)
    n = np.where(np.isfinite(n), n, np.nan)
    with np.errstate(invalid='ignore'):
        n = np.fmax.accumulate(n, axis=-1)
    v = to_values(n, q)
    return np.clip(v, lower, np.inf if upper is None else upper)
