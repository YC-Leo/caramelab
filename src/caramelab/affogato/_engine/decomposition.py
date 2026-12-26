"""Daily-total x hourly-shape decomposition (the Affogato core), with switchable features."""
import numpy as np
import pandas as pd

from ._core import analogue_shapes, eligible, history_candidates
from .annual import blend, cached_proposals, lead_weight
from .base import BaseForecaster, served

class DailyShapeRegressor(BaseForecaster):
    """Forecast = daily total (per-entity Ridge regression) x hourly shape (recent profile blended with analogue days).

    Daily-total features (each can be switched off):
      use_weekday     7 day-of-week indicators
      use_season      annual sine/cosine of day of year
      use_history     15 history features (log total of the issue day and 3-56 day means, its 6 four-hour blocks,
                      recent level and trend)
      use_holidays    public-holiday flag for the target day (needs holidays= in fit)
    Daily-total model: StandardScaler + Ridge(alpha), refit each period on the previous `train_window_days` days
    (at least `min_train_rows` usable days), forecasts clipped at zero.
    Shape: shape_ewma_weight x EW-normalised recent profile (half-life shape_halflife) + the rest from the
    weighted mean of `n_analogues` similar past days in the last `analogue_library_days`.

    External inputs (optional, when the entity arrays carry M['exo'] = {lead: features}, see affogato.exog): the
    external block enters the same daily ridge with its own penalty exog_alpha (columns scaled by
    sqrt(alpha / exog_alpha) after standardising). exog_relevance: a continuous variable is left out of a refit when
    |Spearman rho| between its change feature and the change of the daily total over the training rows is below
    exog_min_rho. Days whose external features are missing use the training mean (neutral); a refit with fewer than
    min_train_rows complete external rows uses the native features only.

    Adaptive annual memory (optional, affogato._engine.annual; all weights 0 by default = the native model):
    annual_mag_weight / annual_shape_weight (a float or 7 per-lead values) blend the annual magnitude expert into the
    daily total and the annual shape template into the hourly shape, on the days where each has support (elsewhere the
    native component is kept). annual_ridge adds the annual magnitude (log) and the growth ratio as a separately
    penalised ridge block (annual_alpha); off by default.
    """

    def __init__(self, use_weekday=True, use_season=True, use_history=True, use_holidays=False,
                 alpha=20., train_window_days=365, min_train_rows=60,
                 shape_ewma_weight=.5, n_analogues=20, shape_halflife=7, analogue_library_days=365,
                 exog_alpha=200., exog_relevance=True, exog_min_rho=.1, annual_mag_weight=0., annual_shape_weight=0.,
                 annual_years=2, annual_ridge=False, annual_alpha=200.):
        self.use_weekday = use_weekday
        self.use_season = use_season
        self.use_history = use_history
        self.use_holidays = use_holidays
        self.alpha = alpha
        self.train_window_days = train_window_days
        self.min_train_rows = min_train_rows
        self.shape_ewma_weight = shape_ewma_weight
        self.n_analogues = n_analogues
        self.shape_halflife = shape_halflife
        self.analogue_library_days = analogue_library_days
        self.exog_alpha = exog_alpha
        self.exog_relevance = exog_relevance
        self.exog_min_rho = exog_min_rho
        self.annual_mag_weight = annual_mag_weight
        self.annual_shape_weight = annual_shape_weight
        self.annual_years = annual_years
        self.annual_ridge = annual_ridge
        self.annual_alpha = annual_alpha

    def _features(self, M, H, L=1):
        cols = []
        if self.use_weekday:
            cols.append(M['cal'][:, :7])
        if self.use_season:
            cols.append(M['cal'][:, 7:9])
        if self.use_history:
            cols.append(H)
        if self.use_holidays:
            cols.append(M['hday'][:, None])
        if not cols:
            raise ValueError('DailyShapeRegressor needs at least one feature group switched on')
        return np.concatenate(cols, axis=1) if len(cols) > 1 else cols[0]

    def _fit_ridge(self, X, e, tr0, p0, px, exo, L, pa=0):
        """Ridge on standardised columns; the external block gets penalty exog_alpha. Identical to sklearn's
        StandardScaler + Ridge when there is no external block."""
        keep = np.ones(X.shape[1], bool)
        mult = np.ones(X.shape[1])
        info = {}
        tr = tr0
        px_end = X.shape[1] - pa
        if pa:
            mult[px_end:] = np.sqrt(self.alpha / self.annual_alpha)
        if px:
            mult[p0:px_end] = np.sqrt(self.alpha / self.exog_alpha)
            trx = tr0 & np.isfinite(X[:, p0:px_end]).all(1)
            if trx.sum() >= self.min_train_rows:
                tr = trx
                if self.exog_relevance:
                    idx = np.flatnonzero(tr)
                    cs = np.r_[0, np.nancumsum(np.where(np.isfinite(e), e, 0))]
                    cn = np.r_[0, np.cumsum(np.isfinite(e))]
                    ref = np.array([(cs[i - L + 1] - cs[i - L - 6]) / max(cn[i - L + 1] - cn[i - L - 6], 1)
                                    if i - L - 6 >= 0 else np.nan for i in idx])
                    de = e[idx] - ref
                    rho = {}
                    for g, name, cont in zip(exo['groups'], exo['names'], exo['cont']):
                        if not cont:
                            continue
                        x = X[idx, p0 + g[1]]
                        ok = np.isfinite(x) & np.isfinite(de)
                        r = abs(pd.Series(x[ok]).corr(pd.Series(de[ok]), method='spearman')) if ok.sum() > 30 else 0.
                        rho[name] = float(r) if np.isfinite(r) else 0.
                        if rho[name] < self.exog_min_rho:
                            keep[[p0 + c for c in g]] = False
                    info['relevance'] = rho
            else:                                    # too few days with external inputs: native features only
                keep[p0:px_end] = False
                info['native_only'] = True
        A = X[tr][:, keep]
        if pa:                                       # annual block: days without a prior year get the training mean
            fill = np.nanmean(np.where(np.isfinite(A), A, np.nan), 0)
            A = np.where(np.isfinite(A), A, np.where(np.isfinite(fill), fill, 0.))
        mu, sd = A.mean(0), A.std(0)
        sd = np.where(sd > 1e-12, sd, 1.)
        Zt = (A - mu) / sd * mult[keep]
        bm = e[tr].mean()
        beta = np.linalg.solve(Zt.T @ Zt + self.alpha * np.eye(A.shape[1]), Zt.T @ (e[tr] - bm))
        info['coef'] = beta
        return dict(keep=keep, mu=mu, sd=sd, mult=mult[keep], bm=bm, beta=beta, p0=p0, info=info, rows=int(tr.sum()))

    def _entity_hourly(self, M, L, ctx):
        n, dt, e = M['n'], M['dt'], M['e']
        targets = np.ones(n, bool)
        _, H, have = history_candidates(M, L, targets)
        okv, okt = eligible(M, L, have, targets)
        Z, V = analogue_shapes(M, L, okt, self.shape_ewma_weight, self.n_analogues, self.shape_halflife,
                               self.analogue_library_days)
        ctx['V'], ctx['okv'] = V, okv
        X0 = self._features(M, H, L)
        exo = M.get('exo')
        Xx = exo['X'][L] if exo is not None else np.zeros((n, 0))
        p0, px = X0.shape[1], Xx.shape[1]
        P = cached_proposals(M, L, self.annual_years) if (self.annual_ridge or lead_weight(self.annual_mag_weight, L) > 0
                                                          or lead_weight(self.annual_shape_weight, L) > 0) else None
        Xa = (np.c_[np.log1p(P['A']), np.log(P['growth'])] if self.annual_ridge else np.zeros((n, 0)))
        pa = Xa.shape[1]
        X = np.c_[X0, Xx, Xa]
        okt = okt & np.isfinite(X0).all(1)
        srv = served(M, L, ctx)
        out = np.full((n, 24), np.nan)
        Efull = np.full(n, np.nan)
        cache = ctx.setdefault('cache', {})
        for k, cut in enumerate(ctx['cuts']):
            ev = okt & (srv == k)
            if not ev.any():
                continue
            key = ('ridge', L, cut)
            if key not in cache:
                tr = okv & np.isfinite(e) & (dt < cut) & (dt >= cut - pd.Timedelta(days=self.train_window_days))
                tr &= np.isfinite(X0).all(1)
                cache[key] = (self._fit_ridge(X, e, tr, p0, px, exo, L, pa) if tr.sum() >= self.min_train_rows
                              else None)
            mdl = cache[key]
            if mdl is None:
                continue
            Q = X[ev][:, mdl['keep']]
            Q = np.where(np.isfinite(Q), Q, mdl['mu'])                    # missing external inputs: neutral
            E = np.maximum(mdl['bm'] + ((Q - mdl['mu']) / mdl['sd'] * mdl['mult']) @ mdl['beta'], 0)
            Efull[ev] = E
        wM, wS = lead_weight(self.annual_mag_weight, L), lead_weight(self.annual_shape_weight, L)
        useM = useS = np.zeros(n, bool)
        Eb, Zb = Efull, Z
        if wM > 0 or wS > 0:
            Eb, Zb, useM, useS = blend(Efull, Z, P, wM, wS)
        ok = np.isfinite(Efull)
        out[ok] = Eb[ok, None] * Zb[ok]
        ctx['parts'] = dict(dt=dt, E=Efull, Z=Z, V=V, Eb=Eb, Zb=Zb, useM=useM, useS=useS, wM=wM, wS=wS)
        return out
