"""Meta-estimators: residual bias correction, lead switching, empirical residual intervals."""
import numpy as np

from ._core import ew_residual_mean
from .base import BaseForecaster


def _sub(ctx, name):
    s = ctx.setdefault(name, {})
    for k in ('cuts', 'strict_quarter'):
        if k in ctx:
            s[k] = ctx[k]
    s.setdefault('cache', {})
    return s


class ResidualBiasCorrector(BaseForecaster):
    """Adds to the wrapped forecaster's output an exponentially weighted mean of its own completed errors at the same
    lead (half-life `halflife` days, over the last `window` days, needs `min_obs` of them; otherwise no correction),
    then clips at zero."""

    def __init__(self, estimator=None, halflife=28, window=112, min_obs=7):
        self.estimator = estimator
        self.halflife = halflife
        self.window = window
        self.min_obs = min_obs

    def _entity_hourly(self, M, L, ctx):
        est = self.estimator if self.estimator is not None else _default_regressor()
        B = est._entity_hourly(M, L, _sub(ctx, 'base'))
        okb = np.isfinite(B).all(1)
        have = okb & M['valid']
        out = np.full_like(B, np.nan)
        for i in np.flatnonzero(okb):
            mu = ew_residual_mean(M['y'], B, have, i, L, self.halflife, self.window, self.min_obs)
            out[i] = np.maximum(B[i] + mu, 0)
        return out


class LeadSwitchForecaster(BaseForecaster):
    """Uses `short_model` for leads below `switch_lead` and `long_model` from `switch_lead` on.
    smooth_profile preset: corrected regression for days 1-2, EWMA profile from day 3 (switch_lead=3)."""

    def __init__(self, short_model=None, long_model=None, switch_lead=3):
        self.short_model = short_model
        self.long_model = long_model
        self.switch_lead = switch_lead

    def _entity_hourly(self, M, L, ctx):
        if L < self.switch_lead:
            return self.short_model._entity_hourly(M, L, _sub(ctx, 'short'))
        return self.long_model._entity_hourly(M, L, _sub(ctx, 'long'))


class ResidualQuantileForecaster(BaseForecaster):
    """Wraps a forecaster and adds day-part prediction intervals: the forecast plus empirical quantiles of its own
    completed day-part errors at the same lead over the last `window` days (needs `min_obs`), clipped at zero.
    predict() then also returns q{10,50,90}_{0..3} columns. Defaults: quantiles (.1, .5, .9),
    window=112, min_obs=28."""

    def __init__(self, estimator=None, quantiles=(.1, .5, .9), window=112, min_obs=28):
        self.estimator = estimator
        self.quantiles = quantiles
        self.window = window
        self.min_obs = min_obs

    def _entity_hourly(self, M, L, ctx):
        return self.estimator._entity_hourly(M, L, _sub(ctx, 'point'))

    def _entity_quantiles(self, M, L, ctx, F=None):
        F = self._entity_hourly(M, L, ctx) if F is None else F
        n = M['n']
        Fd = F.reshape(n, 4, 6).sum(2)
        r = M['D'] - Fd
        okr = np.isfinite(r).all(1) & M['valid']
        Q = np.full((n, 4, len(self.quantiles)), np.nan)
        for i in np.flatnonzero(np.isfinite(Fd).all(1)):
            j = i - L
            a = np.arange(max(0, j - self.window + 1), j + 1)
            a = a[okr[a]]
            if len(a) >= self.min_obs:
                Q[i] = np.maximum(Fd[i][:, None] + np.quantile(r[a], self.quantiles, axis=0).T, 0)
        return Q


def _default_regressor():
    from .decomposition import DailyShapeRegressor
    return DailyShapeRegressor()


class FallbackForecaster(BaseForecaster):
    """Uses `estimator`, and `fallback` for any day the estimator cannot forecast (for example when the
    eligibility rule rejects a day because the same weekday one week back is missing). Useful in live operation."""

    def __init__(self, estimator=None, fallback=None):
        self.estimator = estimator
        self.fallback = fallback

    def _entity_hourly(self, M, L, ctx):
        F = self.estimator._entity_hourly(M, L, _sub(ctx, 'primary'))
        miss = ~np.isfinite(F).all(1)
        if miss.any() and self.fallback is not None:
            G = self.fallback._entity_hourly(M, L, _sub(ctx, 'fallback'))
            F = F.copy()
            F[miss] = G[miss]
        return F
