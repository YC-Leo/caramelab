"""Baseline forecasters: persistence ensemble, seasonal naive, EWMA profile."""
import numpy as np

from ._core import history_candidates
from .base import BaseForecaster


class PersistenceEnsemble(BaseForecaster):
    """Hourly forecast = mean of the same hour over the last `n_days` days up to the issue day.
    Needs at least `min_days` complete days in that window. Defaults: n_days=7, min_days=5."""

    def __init__(self, n_days=7, min_days=5):
        self.n_days = n_days
        self.min_days = min_days

    def _entity_hourly(self, M, L, ctx):
        y, n = M['y'], M['n']
        idx = np.arange(n)
        stack = np.full((self.n_days, n, 24), np.nan)
        for k in range(self.n_days):
            src = idx - L - k
            ok = src >= 0
            stack[k, ok] = y[src[ok]]
        cnt = np.isfinite(stack).all(2).sum(0)
        with np.errstate(invalid='ignore'):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                F = np.nanmean(stack, axis=0)
        F[cnt < self.min_days] = np.nan
        return F


class SeasonalNaive(BaseForecaster):
    """period='day': repeat the issue day (previous-day persistence).
    period='week': repeat the same weekday at least `lead` days back (previous-week persistence)."""

    def __init__(self, period='day'):
        self.period = period

    def _entity_hourly(self, M, L, ctx):
        if self.period not in ('day', 'week'):
            raise ValueError("period must be 'day' or 'week'")
        y, n = M['y'], M['n']
        lag = L if self.period == 'day' else 7 * ((L + 6) // 7)
        F = np.full((n, 24), np.nan)
        F[lag:] = y[:n - lag]
        return F


class EWMAProfile(BaseForecaster):
    """Hourly forecast = exponentially weighted mean of the valid days in the last `window` days up to the issue day
    (half-life `halflife` days). Long-horizon component of the smooth_profile preset: halflife=7, window=56.
    A day is forecast only when enough valid days exist in each history sub-window."""

    def __init__(self, halflife=7, window=56):
        self.halflife = halflife
        self.window = window

    def _entity_hourly(self, M, L, ctx):
        n, y, valid = M['n'], M['y'], M['valid']
        P, _, have = history_candidates(M, L, np.ones(n, bool))
        if self.halflife == 7 and self.window == 56:
            return np.where(have[:, None], P[:, 7], np.nan)
        F = np.full((n, 24), np.nan)
        for i in np.flatnonzero(have):
            j = i - L
            a = np.arange(max(0, j - self.window + 1), j + 1)
            a = a[valid[a]]
            if len(a):
                F[i] = np.average(y[a], axis=0, weights=2. ** (-(j - a) / self.halflife))
        return F
