"""Base class: scikit-learn style API for per-entity day-ahead to week-ahead forecasters.

Data format (a "panel"): a pandas DataFrame with columns
    entity (str), date (local calendar day), h0 ... h23 (hourly values of that day).
One row per entity-day. Only complete days should be included; missing days are simply absent (never imputed).

Every forecaster is a local model: it learns each entity separately from that entity's own history.

    model.fit(panel)                         # learn per-entity state from the history in `panel`
    model.predict(leads=range(1, 8))         # forecast the days after each entity's last observed day
    model.predict(newer_panel)               # same fitted state, features from newer data

All hyper-parameters are constructor arguments, so get_params / set_params / clone / GridSearch-style loops work.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from ._core import HOURS, build_entity, serving_cut

PARTS = ('night', 'morning', 'afternoon', 'evening')


def check_panel(panel):
    if not isinstance(panel, pd.DataFrame):
        raise TypeError('panel must be a pandas DataFrame with columns entity, date, h0..h23')
    miss = {'entity', 'date', *HOURS} - set(panel.columns)
    if miss:
        raise ValueError(f'panel is missing columns: {sorted(miss)[:5]}')
    p = panel[['entity', 'date', *HOURS]].copy()
    p['entity'] = p.entity.astype(str)
    p['date'] = pd.to_datetime(p.date).dt.normalize()
    if p.duplicated(['entity', 'date']).any():
        raise ValueError('panel has duplicate entity/date rows')
    return p.sort_values(['entity', 'date'], kind='stable')


class BaseForecaster(BaseEstimator):
    """Subclasses implement _entity_hourly(M, L, ctx) -> (n, 24) hourly forecasts for every day of the entity's arrays
    that the model can forecast at lead L (NaN elsewhere), using only data up to each day's issue day."""

    # ------------------------------------------------------------------ public API
    def fit(self, panel, holidays=None, leads=range(1, 8), exog=None):
        """Learn per-entity state from `panel` (history up to each entity's last day): per-entity regressions refit at
        the training end, completed-error statistics, scales. holidays: optional set of dates (or dict entity -> set).
        The entity scales computed here are frozen: predict() on newer data reuses them, so features keep the scale
        the regressions were trained on. exog: optional dict entity -> affogato.exog.ExogTable (external inputs; the
        tables are frozen on the training end here)."""
        p = check_panel(panel)
        self.entities_, self._hist, self._ctx, self.scales_ = [], {}, {}, {}
        self._exog = dict(holidays=holidays, tables=exog or {})
        self.train_end_ = p.date.max()
        for t in self._exog['tables'].values():
            t.freeze(self.train_end_)
        for m, g in p.groupby('entity', sort=False):
            self._hist[m] = g
            self.entities_.append(m)
        self.n_entities_ = len(self.entities_)
        for m, g in self._hist.items():             # train now, so predict() only applies fitted state
            M = self._arrays(g, pad_days=max(leads), entity=m)
            self.scales_[m] = (M['scale'], M['dscale'])     # frozen: predict() on newer data reuses them
            for L in leads:
                self._entity_hourly(M, L, self._live_ctx(m, L))
        return self

    def predict(self, panel=None, leads=range(1, 8), max_lead=None):
        """Forecast the `leads` days after each entity's last observed day. Returns a long DataFrame with columns
        entity, issue_date, date, lead, F0..F3 (day-part totals: night, morning, afternoon, evening), y0..y23 (hourly values).
        With no panel, uses the history given to fit. Models are not refit: refit by calling fit again."""
        self._check_fitted()
        hist = self._hist if panel is None else {m: g for m, g in check_panel(panel).groupby('entity', sort=False)}
        leads = list(leads)
        pad = max(leads) if max_lead is None else max_lead
        out = []
        for m, g in hist.items():
            if m not in self._hist:
                raise ValueError(f'entity {m} was not seen in fit')
            M = self._arrays(g, pad_days=pad, entity=m)
            last = g.date.max()
            for L in leads:
                ctx = self._live_ctx(m, L)
                F = self._entity_hourly(M, L, ctx)
                i = int(np.flatnonzero(M['dt'] == last + pd.Timedelta(days=L))[0])
                Q = self._entity_quantiles(M, L, ctx, F)[[i]] if hasattr(self, '_entity_quantiles') else None
                out.append(_rows(m, M['dt'][[i]], L, F[[i]], issue=last, Q=Q, qs=getattr(self, 'quantiles', None)))
        return pd.concat(out, ignore_index=True) if out else pd.DataFrame()

    # ------------------------------------------------------------------ internals
    def _check_fitted(self):
        if not hasattr(self, 'entities_'):
            raise RuntimeError(f'{type(self).__name__} is not fitted: call fit(panel) first')

    def _arrays(self, g, pad_days=0, eval_start=None, entity=None):
        ex = getattr(self, '_exog', {}) or {}
        hol = ex.get('holidays')
        if isinstance(hol, dict):
            hol = hol.get(entity, set())
        sc, dsc = getattr(self, 'scales_', {}).get(entity, (None, None)) if eval_start is None else (None, None)
        M = build_entity(g.date.values, g[HOURS].values, eval_start=eval_start, pad_days=pad_days,
                         holidays=hol, scale=sc, dscale=dsc)
        table = (ex.get('tables') or {}).get(entity)
        if table is not None:
            X = {}
            for L in range(1, 8):
                X[L], groups, names, cont = table.features(M['dt'], L)
            M['exo'] = dict(X=X, groups=groups, names=names, cont=cont)
        return M

    def _live_ctx(self, entity, L):
        """Context for live prediction: refit cuts end at the training end (the last cut serves the future)."""
        key = (entity, L)
        if key not in self._ctx:
            self._ctx[key] = dict(cuts=_cuts_ending(self.train_end_ + pd.Timedelta(days=1)), cache={}, strict_quarter=False)
        return self._ctx[key]

    def _entity_hourly(self, M, L, ctx):           # pragma: no cover - abstract
        raise NotImplementedError


def _cuts_ending(final_cut, n_back=6, freq='QS'):
    """Quarterly refit cuts: the final cut at the training end plus earlier quarter starts (for residual windows)."""
    q = pd.date_range(final_cut - pd.DateOffset(months=3 * n_back), final_cut, freq=freq)
    return [c for c in q if c < final_cut] + [pd.Timestamp(final_cut)]


def _rows(entity, dates, L, F, issue=None, Q=None, qs=None):
    Fd = F.reshape(len(F), 4, 6).sum(2)
    cols = {'entity': entity, 'date': dates, 'lead': L}
    cols['issue_date'] = pd.DatetimeIndex(dates) - pd.Timedelta(days=L) if issue is None else issue
    for p in range(4):
        cols[f'F{p}'] = Fd[:, p]
    for h in range(24):
        cols[f'y{h}'] = F[:, h]
    if Q is not None:
        for qi, q in enumerate(qs):
            for p in range(4):
                cols[f'q{int(round(q * 100))}_{p}'] = Q[:, p, qi]
    return pd.DataFrame(cols)


def served(M, L, ctx):
    return serving_cut(M['dt'], L, ctx['cuts'], ctx.get('strict_quarter', True))
