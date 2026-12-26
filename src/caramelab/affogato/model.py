"""The Affogato estimator: fit / predict / update / save / load on one hourly series."""
from __future__ import annotations

import dataclasses
import copy
import json
import warnings
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError as _SkNotFittedError

from . import __version__
from .config import AffogatoConfig
from . import annual as _annual
from .exog import ExogTable
from .resolution import infer_resolution, quantize_days, quantize_quantiles
from .validation import HOURS, InputError, as_series, slot_times, to_days
from ._engine.baselines import EWMAProfile, PersistenceEnsemble
from ._engine.correction import LeadSwitchForecaster, ResidualBiasCorrector, ResidualQuantileForecaster
from ._engine.decomposition import DailyShapeRegressor

MAX_HORIZON = 168
EXOG_DIAG_COLS = ['stage', 'lead_day', 'variable', 'relevance', 'used', 'effect', 'train_rows']
PARTS = ('night', 'morning', 'afternoon', 'evening')
_ID = 'series'


def _engine(c: AffogatoConfig, annual_mag=0., annual_shape=0.):
    """The engine for a configuration; annual_mag / annual_shape (float or 7 per-lead weights) give the annual engine."""
    dsr = DailyShapeRegressor(use_weekday=c.use_weekday, use_season=c.use_season, use_history=c.use_history,
                              use_holidays=c.use_holidays, alpha=c.alpha, train_window_days=c.train_window_days,
                              min_train_rows=c.min_train_rows, shape_ewma_weight=c.shape_ewma_weight,
                              n_analogues=c.n_analogues, shape_halflife=c.shape_halflife,
                              analogue_library_days=c.analogue_library_days, exog_alpha=c.exog_alpha,
                              exog_relevance=c.exog_relevance, exog_min_rho=c.exog_min_rho,
                              annual_mag_weight=annual_mag, annual_shape_weight=annual_shape,
                              annual_years=c.annual_years)
    short = ResidualBiasCorrector(dsr, halflife=c.resid_halflife, window=c.resid_window, min_obs=c.resid_min_obs)
    point = LeadSwitchForecaster(short, EWMAProfile(halflife=c.long_halflife, window=c.long_window),
                                 switch_lead=c.switch_lead)
    return ResidualQuantileForecaster(point, quantiles=c.quantiles, window=c.quantile_window,
                                      min_obs=c.quantile_min_obs)


def _find(ctx, key):
    """First value stored under `key` anywhere in a nested engine context."""
    if key in ctx:
        return ctx[key]
    for v in ctx.values():
        if isinstance(v, dict):
            f = _find(v, key)
            if f is not None:
                return f
    return None


def _ridge_fits(ctx):
    """(refit cut, fitted daily regression) pairs stored anywhere in an engine context (wrappers nest them)."""
    for k, v in ctx.items():
        if k == 'cache' and isinstance(v, dict):
            for ck, cv in v.items():
                if isinstance(ck, tuple) and ck and ck[0] == 'ridge' and cv is not None:
                    yield ck[2], cv
        elif isinstance(v, dict):
            yield from _ridge_fits(v)


AUTO_RESOLUTION_DAYS = 7    # target_resolution='auto' looks only at the most recent week of observations
_AUTO_MIN_VALUES = 10


def _resolve_resolution(c, y, previous=None, refresh=False):
    """The increment used for constrained forecasts: explicit value, inferred value ('auto') or None.

    'auto' looks only at the last ``AUTO_RESOLUTION_DAYS`` days of observations (never the full history), at fit and
    again at every update. When that week has fewer than 10 non-zero values the increment cannot be told: fit gives
    continuous forecasts, update keeps the increment found before."""
    q = c.target_resolution
    if q == 'auto':
        recent = y[y.index > y.index.max() - pd.Timedelta(days=AUTO_RESOLUTION_DAYS)].to_numpy(float)
        enough = int((np.isfinite(recent) & (recent != 0)).sum()) >= _AUTO_MIN_VALUES
        if refresh and not enough:
            return previous
        q = infer_resolution(recent, min_values=_AUTO_MIN_VALUES)
        if q is None:
            why = 'too few non-zero values' if not enough else 'no common increment'
            warnings.warn(f"target_resolution='auto': {why} in the last {AUTO_RESOLUTION_DAYS} days of observations; "
                          'forecasts stay continuous', stacklevel=3)
    if q is not None and c.output_dtype == 'Int64' and not float(q).is_integer():
        raise InputError(f"output_dtype='Int64' needs an integer resolution (inferred {q})")
    return None if q is None else float(q)


def _apply_resolution(r, c, q, tz):
    """Bounds and target resolution on the daily rows of a raw forecast (in place). Keeps the continuous values in
    c0..c23; recomputes the day-part totals F0..F3 from the final values and puts quantiles on the grid."""
    Y = [f'y{h}' for h in range(24)]
    r = r.sort_values('lead').reset_index(drop=True)
    X = r[Y].to_numpy(float)
    st = slot_times(r.date, tz)
    valid = np.zeros(X.shape, bool)
    pos = {d: i for i, d in enumerate(pd.DatetimeIndex(r.date))}
    valid[[pos[d] for d in st.date], st.slot.to_numpy()] = True
    hi = np.inf if c.upper_bound is None else c.upper_bound
    Xc = np.where(np.isfinite(X), np.clip(X, c.lower_bound, hi), np.nan)
    for h in range(24):
        r[f'c{h}'] = Xc[:, h]
    if q is None:
        Xf = Xc
    else:
        Xf, info = quantize_days(Xc, q, c.resolution_reconcile, 'shape', valid, c.lower_bound, c.upper_bound)
        r['target_units'] = info['target']
    r[Y] = Xf
    for p in range(4):
        r[f'F{p}'] = np.where(valid[:, 6 * p:6 * p + 6], Xf[:, 6 * p:6 * p + 6], 0).sum(1)
        r.loc[~np.isfinite(Xf).all(1), f'F{p}'] = np.nan
        qc = [k for k in r.columns if k.startswith('q') and k.endswith(f'_{p}')]
        if q is not None and qc:
            qc = sorted(qc, key=lambda k: int(k[1:].split('_')[0]))
            r[qc] = quantize_quantiles(r[qc].to_numpy(float), q, c.lower_bound)
    return r


def _annual_state(st):
    if not st:
        return None
    rep = [{k: (v.item() if hasattr(v, 'item') else v) for k, v in r.items()} for r in st['report']]
    return dict(wM=list(st['wM']), wS=list(st['wS']), report=rep, established_at=st['established_at'],
                mode=st.get('mode'), n_days=st.get('n_days', 0))



class NotFittedError(RuntimeError, _SkNotFittedError):
    """Raised when a model is used before ``fit``.

    It is also an instance of ``sklearn.exceptions.NotFittedError`` (and so of ``ValueError`` and
    ``AttributeError``) and of ``RuntimeError``, so either kind of ``except`` clause catches it.
    """

def _check_horizon(horizon):
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)):
        raise ValueError('horizon must be an integer number of hours')
    if horizon <= 0 or horizon % 24 or horizon > MAX_HORIZON:
        raise ValueError(f'horizon must be a multiple of 24 between 24 and {MAX_HORIZON} hours (got {horizon})')
    return int(horizon) // 24


class ForecastBundle(NamedTuple):
    """Result of ``Affogato.predict_bundle``: three results of one forecast computation.

    Attributes
    ----------
    forecast : pandas.DataFrame
        As returned by ``predict``.
    diagnostics : pandas.DataFrame
        As returned by ``forecast_diagnostics``.
    summary : dict
        As returned by ``describe_series``.
    """
    forecast: pd.DataFrame
    diagnostics: pd.DataFrame
    summary: dict


class Affogato:
    """Forecast a non-negative hourly series by its daily totals and hourly shapes.

    Each forecast day is split into its total, from a ridge regression per lead day refit on a schedule, and its
    hourly shape, from similar past days and optionally a smoothed recent profile. Recent errors at the same lead
    day are fed back as a correction. Forecasts are issued at a local day boundary for whole days, 1 to 7 days
    ahead.

    Parameters
    ----------
    preset : {'default', 'smooth_profile', 'short_history'}, default='default'
        Starting configuration (see ``PRESETS`` and the model guide).
    **params
        Any field of :class:`AffogatoConfig`, overriding the preset.

    Attributes
    ----------
    config : AffogatoConfig
        The validated configuration in use.

    See Also
    --------
    caramelab.crepe.Crepe : Forecasts by retrieving what followed similar past days.

    Notes
    -----
    :meth:`fit` estimates the regression coefficients and stores the history; :meth:`update` adds newer data;
    prediction methods never change the model. Results are deterministic.

    Examples
    --------
    >>> from caramelab.affogato import Affogato
    >>> model = Affogato().fit(y)          # y: hourly pandas Series with a DatetimeIndex
    >>> week = model.predict(horizon=168)
    """

    def __init__(self, preset: str = 'default', **params):
        self._preset = preset
        self._overrides = dict(params)
        self.config = AffogatoConfig.from_preset(preset, **params)

    # ------------------------------------------------------------------ parameters
    def get_params(self, deep: bool = True) -> dict:
        """Parameters of the model: the preset and every field of :class:`AffogatoConfig`.

        Values passed to the constructor or to :meth:`set_params` are returned as the same objects, so
        ``sklearn.base.clone`` returns an equivalent unfitted model.

        Parameters
        ----------
        deep : bool, default=True
            Accepted for compatibility; the model has no nested estimators.

        Returns
        -------
        dict
        """
        return {'preset': self._preset,
                **{f.name: self._overrides.get(f.name, getattr(self.config, f.name))
                   for f in dataclasses.fields(self.config)}}

    def set_params(self, **params) -> 'Affogato':
        """Change parameters; a fitted model must be fitted again afterwards.

        Parameters
        ----------
        **params
            ``preset`` and/or any field of :class:`AffogatoConfig`. Changing the preset drops earlier overrides.

        Returns
        -------
        Affogato
            The model itself, unfitted.

        Raises
        ------
        ValueError
            If a name is unknown or a value is invalid.
        """
        preset = params.pop('preset', self._preset)
        over = {**(self._overrides if preset == self._preset else {}), **params}
        self.config = AffogatoConfig.from_preset(preset, **over)
        self._preset, self._overrides = preset, over
        for a in ('_est', '_fb', '_exog'):
            self.__dict__.pop(a, None)
        return self

    def __repr__(self):
        base = AffogatoConfig.from_preset(self._preset)
        over = ', '.join(f'{k}={v!r}' for k, v in self._overrides.items()
                         if getattr(base, k) != getattr(self.config, k))
        return f"Affogato(preset={self._preset!r}{', ' + over if over else ''})"

    # ------------------------------------------------------------------ fitting
    def fit(self, y, timestamps=None, holidays=None, exog=None, exog_forecasts=None,
            exog_variables=None) -> 'Affogato':
        """Fit the model on an hourly series.

        Parameters
        ----------
        y : pandas.Series or array-like
            Non-negative hourly values: a Series with a DatetimeIndex, or a 1-D array together with ``timestamps``.
        timestamps : array-like, optional
            One timestamp per value when ``y`` is an array.
        holidays : array-like of dates, optional
            Past and future holiday dates. Used by ``use_holidays=True`` and, with external inputs, by the calendar
            flags (``exog_calendar``).
        exog : pandas.DataFrame, optional
            Hourly observations of external inputs (see ``affogato.exog`` for the data contract).
        exog_forecasts : pandas.DataFrame, optional
            Issued forecasts of the external inputs: columns ``issued_at``, ``timestamp`` and one per variable.
        exog_variables : list of str or dict, optional
            The external variables to use: column names, or a dict name -> {'type': ..., 'source': ...}. Without
            external inputs the model is exactly the univariate model.

        Returns
        -------
        Affogato
            The fitted model.

        Raises
        ------
        InputError
            If the series or the external inputs break the input contract.
        """
        y = as_series(y, timestamps)
        self._y = y.sort_index()
        self._holidays = None if holidays is None else sorted({pd.Timestamp(h).normalize() for h in holidays})
        if self.config.use_holidays and self._holidays is None:
            raise InputError('use_holidays=True needs holidays=[...] in fit')
        self._exog = None
        if exog is not None or exog_forecasts is not None or exog_variables is not None:
            if exog is None:
                raise InputError('external inputs need exog= (observed history of each variable)')
            tz = None if self._y.index.tz is None else str(self._y.index.tz)
            self._exog = ExogTable(exog_variables, exog, exog_forecasts, holidays=self._holidays,
                                   calendar=self.config.exog_calendar, tz=tz)
        self._q = _resolve_resolution(self.config, self._y)
        self._refit(full=True)
        return self

    def update(self, y_new, timestamps=None, refit=None, exog=None, exog_forecasts=None) -> 'Affogato':
        """Add newer observations without refitting from scratch.

        Error-correction histories and features always use the new data. The regression is refit when
        ``refit=True``, or with ``refit=None`` once ``refit_months`` have passed since the last refit.

        Parameters
        ----------
        y_new : pandas.Series or array-like
            Observations after the current history.
        timestamps : array-like, optional
            One timestamp per value when ``y_new`` is an array.
        refit : bool, optional
            Force (True) or prevent (False) a refit; None follows the schedule.
        exog, exog_forecasts : pandas.DataFrame, optional
            Newer external observations and issued forecasts (models fitted with external inputs).

        Returns
        -------
        Affogato
            The updated model.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        """
        self._check_fitted()
        if (exog is not None or exog_forecasts is not None) and getattr(self, '_exog', None) is None:
            raise InputError('this model was fitted without external inputs: refit with fit(..., exog=...)')
        if getattr(self, '_exog', None) is not None:
            self._exog.add(exog, exog_forecasts)
        y_new = as_series(y_new, timestamps).sort_index()
        if y_new.index.min() <= self._y.index.max():
            raise InputError('update() needs observations after the last fitted timestamp '
                             f'({self._y.index.max()}); refit with fit() to change history')
        if (y_new.index.tz is None) != (self._y.index.tz is None):
            raise InputError('update() data must use the same time-zone convention as fit()')
        self._y = pd.concat([self._y, y_new])
        self._q = _resolve_resolution(self.config, self._y, getattr(self, '_q', None), refresh=True)
        days, _ = to_days(self._y)
        last = days.date[np.isfinite(days[HOURS].to_numpy()).all(1)].max()
        due = last >= self._fit_end + pd.DateOffset(months=self.config.refit_months) - pd.Timedelta(days=1)
        self._refit(full=bool(refit) if refit is not None else bool(due))
        return self

    def _refit(self, full):
        days, info = to_days(self._y)
        ok = np.isfinite(days[HOURS].to_numpy()).all(1)
        if not ok.any():
            raise InputError('no complete day in the series: Affogato needs whole days of hourly values')
        panel = days[ok].assign(entity=_ID)
        self._days, self._info, self._panel = days, info, panel
        self._last_day = panel.date.max()
        hol = None if self._holidays is None else {h.date() for h in self._holidays}
        if full or not hasattr(self, '_est'):
            self._est = _engine(self.config)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                exo = None if getattr(self, '_exog', None) is None else {_ID: self._exog}
                self._est.fit(panel, holidays=hol, exog=exo)
            self._fit_end = self._last_day
            self._setup_annual(panel, hol, exo)
        if self.config.fallback:
            self._fb = PersistenceEnsemble(n_days=self.config.fallback_days, min_days=1).fit(panel)

    def _setup_annual(self, panel, hol, exo):
        """Annual memory state at a full refit: weights (forced, restored from a saved model, kept from the last
        establishment, or established now) and the separate annual engine. annual_memory='off': nothing."""
        c = self.config
        self._est_a = None
        if c.annual_memory == 'off':
            self._annual = None
            return
        prev = getattr(self, '_annual', None)
        if c.annual_memory == 'force':
            st = dict(wM=_annual.expand7(c.annual_magnitude_weight), wS=_annual.expand7(c.annual_shape_weight),
                      report=[], established_at=None, mode='force', n_days=0)
        elif getattr(self, '_annual_restore', None) is not None:
            st = self._annual_restore
            self._annual_restore = None
        elif prev is not None and prev.get('established_at') and pd.Timestamp(prev['established_at']) + pd.DateOffset(
                months=c.annual_reestablish_months) > self._fit_end:
            st = prev
        else:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                st = _annual.establish(self, _engine)
            st['mode'] = 'auto'
        self._annual = st
        if any(w > 0 for w in st['wM'] + st['wS']):
            self._est_a = _engine(c, st['wM'], st['wS'])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                self._est_a.fit(panel, holidays=hol, exog=exo)

    def _annual_lead_info(self, n):
        """Per lead day: whether an accepted annual component has support for the target day (else native)."""
        st = getattr(self, '_annual', None)
        if st is None or getattr(self, '_est_a', None) is None:
            return {}
        M = self._est_a._arrays(self._panel, pad_days=n, entity=_ID)
        last = self._panel.date.max()
        out = {}
        for L in range(1, n + 1):
            i = int(np.flatnonzero(M['dt'] == last + pd.Timedelta(days=L))[0])
            wM, wS = st['wM'][L - 1], st['wS'][L - 1]
            a = _annual.availability(M, L, i, self.config.annual_years, wM, wS)
            a.update(weight_magnitude=wM, weight_shape=wS, active=bool(a['magnitude'] or a['shape']))
            out[L] = a
        return out

    def annual_report(self) -> pd.DataFrame:
        """What the annual memory established at fit time.

        Returns
        -------
        pandas.DataFrame
            One row per lead group and candidate weight (and component, where the model has several): validation
            gains, fold wins, support, whether it was accepted and why. Empty when ``annual_memory='off'``.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        """
        self._check_fitted()
        st = getattr(self, '_annual', None)
        return pd.DataFrame(st['report']) if st else pd.DataFrame()

    def __sklearn_tags__(self):
        """scikit-learn estimator tags (scikit-learn >= 1.6): a forecaster that must be fitted before use."""
        from sklearn.utils import Tags, TargetTags
        return Tags(estimator_type=None, target_tags=TargetTags(required=True), requires_fit=True)

    def __sklearn_is_fitted__(self) -> bool:
        """True once ``fit`` has run (used by ``sklearn.utils.validation.check_is_fitted``)."""
        return hasattr(self, '_est')

    def _check_fitted(self):
        if not self.__sklearn_is_fitted__():
            raise NotFittedError('this Affogato model is not fitted: call fit(y) first')

    # ------------------------------------------------------------------ prediction
    def _raw(self, horizon, exog=None, exog_forecasts=None):
        self._check_fitted()
        n = _check_horizon(horizon)
        leads = range(1, n + 1)
        table = getattr(self, '_exog', None)
        if (exog is not None or exog_forecasts is not None) and table is None:
            raise InputError('this model was fitted without external inputs: refit with fit(..., exog=...)')
        engines = [e for e in (self._est, getattr(self, '_est_a', None)) if e is not None]
        if table is not None and (exog is not None or exog_forecasts is not None):
            table = copy.deepcopy(table).add(exog, exog_forecasts)      # predict() never changes the model
            for e in engines:
                e._exog['tables'][_ID] = table
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                r = self._est.predict(self._panel, leads=leads)
                ra = self._est_a.predict(self._panel, leads=leads) if len(engines) > 1 else None
                fb = self._fb.predict(self._panel, leads=leads) if self.config.fallback else None
        finally:
            if table is not None:
                for e in engines:
                    e._exog['tables'][_ID] = self._exog
        r['engine'] = 'native'
        if ra is not None:                       # annual engine row only where an accepted component has support
            info = self._annual_lead_info(n)
            use = r.lead.map(lambda L: info[int(L)]['active']).to_numpy(bool)
            use = use & np.isfinite(ra[[f'y{h}' for h in range(24)]].to_numpy()).all(1)
            cols = [k for k in ra.columns if k[0] in 'yFq' and k not in ('entity',)]
            r.loc[use, cols] = ra.loc[use, cols].to_numpy()
            r.loc[use, 'engine'] = 'annual'
        Y = [f'y{h}' for h in range(24)]
        ok = np.isfinite(r[Y].to_numpy()).all(1)
        r['status'] = np.where(ok, 'ok', 'insufficient_history')
        if table is not None:
            miss = np.zeros(len(r), bool)
            for L in sorted(r.lead.unique()):
                m = (r.lead == L).to_numpy()
                X = table.features(pd.DatetimeIndex(r.date[m]), int(L))[0]
                miss[m] = ~np.isfinite(X).all(1) if X.shape[1] else False
            r.loc[ok & miss, 'status'] = 'ok_exog_missing'
        if fb is not None:
            fok = np.isfinite(fb[Y].to_numpy()).all(1)
            use = ~ok & fok
            r.loc[use, Y] = fb.loc[use, Y].to_numpy()
            for p in range(4):
                r.loc[use, f'F{p}'] = fb.loc[use, f'F{p}'].to_numpy()
            r.loc[use, 'status'] = 'fallback'
        c = self.config
        if getattr(self, '_q', None) is not None or c.upper_bound is not None or c.lower_bound > 0:
            r = _apply_resolution(r, c, getattr(self, '_q', None), self._info['tz'])
        return r

    def predict(self, horizon: int = 24, exog=None, exog_forecasts=None) -> pd.DataFrame:
        """Hourly point forecasts.

        Parameters
        ----------
        horizon : int, default=24
            Hours to forecast after the last complete day: 24, 48, ..., 168 (1 to 7 days).
        exog : pandas.DataFrame, optional
            Latest external observations (hourly), for models fitted with external inputs. Used for this call only.
        exog_forecasts : pandas.DataFrame, optional
            Latest issued forecasts of the external inputs (columns ``issued_at``, ``timestamp``, one per variable).
            Used for this call only.

        Returns
        -------
        pandas.DataFrame
            Indexed by timestamp, with columns ``forecast``, ``lead_day``, ``issue_date`` and ``status``.
            ``status`` is 'ok', 'ok_exog_missing' (made with neutral values for an external input that was not
            available), 'fallback' (the model could not forecast the day; filled by the average of the last days at
            the same hour) or 'insufficient_history'.
            With a target resolution, ``forecast`` is on the grid of increments (each day's hours add up to the day's
            whole-unit total) and ``forecast_continuous`` holds the unconstrained forecast; both are float64 unless
            ``output_dtype='Int64'``.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        """
        return self._long(self._raw(horizon, exog, exog_forecasts))

    def _long(self, r):
        long = r.melt(id_vars=['date', 'lead', 'issue_date', 'status'], value_vars=[f'y{h}' for h in range(24)],
                      var_name='slot', value_name='forecast')
        long['slot'] = long.slot.str[1:].astype(int)
        cols = ['forecast', 'lead_day', 'issue_date', 'status']
        if getattr(self, '_q', None) is not None:
            cont = r.melt(id_vars=['date'], value_vars=[f'c{h}' for h in range(24)], var_name='slot',
                          value_name='forecast_continuous')
            cont['slot'] = cont.slot.str[1:].astype(int)
            long = long.merge(cont, on=['date', 'slot'])
            cols.append('forecast_continuous')
        st = slot_times(r.date, self._info['tz'])
        out = st.merge(long, on=['date', 'slot']).sort_values('timestamp')
        out = out.rename(columns={'lead': 'lead_day'}).set_index('timestamp')
        if self.config.output_dtype == 'Int64' and getattr(self, '_q', None) is not None:
            out['forecast'] = out.forecast.round().astype('Int64')
        return out[cols]

    def predict_bundle(self, horizon: int = 24, exog=None, exog_forecasts=None, *, entity_id=None, run_id=None,
                       additive: bool = True) -> ForecastBundle:
        """Forecast, per-day diagnostics and series summary from one forecast computation.

        Read-only, like :meth:`predict`.

        Parameters
        ----------
        horizon : int, default=24
            Hours to forecast after the last complete day: 24, 48, ..., 168 (1 to 7 days).
        exog : pandas.DataFrame, optional
            Latest external observations (hourly), for models fitted with external inputs. Used for this call only.
        exog_forecasts : pandas.DataFrame, optional
            Latest issued forecasts of the external inputs (columns ``issued_at``, ``timestamp``, one per variable).
            Used for this call only.
        entity_id, run_id : str, optional
            Labels stored in the summary.
        additive : bool, default=True
            As in :meth:`describe_series`.

        Returns
        -------
        ForecastBundle
            Named tuple ``(forecast, diagnostics, summary)``: the :meth:`predict` table, the
            :meth:`forecast_diagnostics` table and the :meth:`describe_series` row for the same computation.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        """
        from . import summary as _summary
        raw = self._raw(horizon, exog, exog_forecasts)
        diag = self._diag_from_raw(raw, horizon)
        self._summary_additive = additive
        row = _summary.build_row(self, entity_id=entity_id, horizon=horizon, run_id=run_id, diag=diag)
        return ForecastBundle(self._forecast_from_raw(raw), diag, row)

    def predict_quantiles(self, horizon: int = 24, exog=None, exog_forecasts=None) -> pd.DataFrame:
        """Day-part intervals: night (0-6 h), morning (6-12), afternoon (12-18), evening (18-24).

        For each day-part, the point total and empirical quantiles (``quantiles``) of the model's own past errors at
        the same lead day. Coverage on new data is not guaranteed.

        Parameters
        ----------
        horizon : int, default=24
            Hours to forecast after the last complete day: 24, 48, ..., 168 (1 to 7 days).
        exog : pandas.DataFrame, optional
            Latest external observations (hourly), for models fitted with external inputs. Used for this call only.
        exog_forecasts : pandas.DataFrame, optional
            Latest issued forecasts of the external inputs (columns ``issued_at``, ``timestamp``, one per variable).
            Used for this call only.

        Returns
        -------
        pandas.DataFrame
            One row per day and day-part: ``date``, ``lead_day``, ``part``, ``start_hour``, ``forecast``, one column
            per quantile (``q10``, ``q50``, ``q90`` by default) and ``status``.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        """
        r = self._raw(horizon, exog, exog_forecasts)
        qs = [int(round(q * 100)) for q in self.config.quantiles]
        rows = []
        for p, name in enumerate(PARTS):
            d = pd.DataFrame({'date': r.date, 'lead_day': r.lead, 'part': name, 'start_hour': 6 * p,
                              'forecast': r[f'F{p}'], 'status': r.status})
            for q in qs:
                col = f'q{q}_{p}'
                d[f'q{q}'] = np.where(r.status.isin(['ok', 'ok_exog_missing']), r[col], np.nan) if col in r else np.nan
            rows.append(d)
        return pd.concat(rows).sort_values(['date', 'start_hour']).reset_index(drop=True)

    def predict_peak(self, horizon: int = 24, exog=None, exog_forecasts=None) -> pd.DataFrame:
        """Peak hour of each forecast day: the hour with the highest point forecast.

        Parameters
        ----------
        horizon : int, default=24
            Hours to forecast after the last complete day: 24, 48, ..., 168 (1 to 7 days).
        exog : pandas.DataFrame, optional
            Latest external observations (hourly), for models fitted with external inputs. Used for this call only.
        exog_forecasts : pandas.DataFrame, optional
            Latest issued forecasts of the external inputs (columns ``issued_at``, ``timestamp``, one per variable).
            Used for this call only.

        Returns
        -------
        pandas.DataFrame
            One row per day: ``lead_day``, ``date``, ``peak_time``, ``peak_hour`` (0-23, local), ``peak_value`` (the
            forecast at that hour) and ``status``.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        """
        r = self._raw(horizon, exog, exog_forecasts)
        f = self._long(r).reset_index()
        st = slot_times(r.date, self._info['tz'])
        f = f.merge(st, on='timestamp', how='left')
        if 'forecast_continuous' in f:               # equal values on the grid: the larger continuous value wins
            f = f.sort_values(['lead_day', 'forecast', 'forecast_continuous'], ascending=[True, False, False])
            g = f.groupby('lead_day', as_index=False).head(1).sort_values('lead_day')
        else:
            g = f.loc[f.groupby('lead_day').forecast.idxmax()]
        g = g.rename(columns={'timestamp': 'peak_time', 'forecast': 'peak_value', 'slot': 'peak_hour'})
        return g[['lead_day', 'date', 'peak_time', 'peak_hour', 'peak_value', 'status']].reset_index(drop=True)

    def _forecast_from_raw(self, r):
        return self._long(r)

    def _diag_from_raw(self, r, horizon):
        return self._diag(r, _check_horizon(horizon))

    def forecast_diagnostics(self, horizon: int = 24, exog=None, exog_forecasts=None) -> pd.DataFrame:
        """How each forecast day was built: one row per lead day.

        Runs the same computation as :meth:`predict` and never changes the model or the forecasts. The columns are
        described in ``affogato.summary.data_dictionary()``.

        Parameters
        ----------
        horizon : int, default=24
            Hours to forecast after the last complete day: 24, 48, ..., 168 (1 to 7 days).
        exog : pandas.DataFrame, optional
            Latest external observations (hourly), for models fitted with external inputs. Used for this call only.
        exog_forecasts : pandas.DataFrame, optional
            Latest issued forecasts of the external inputs (columns ``issued_at``, ``timestamp``, one per variable).
            Used for this call only.

        Returns
        -------
        pandas.DataFrame

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        """
        n = _check_horizon(horizon)
        return self._diag(self._raw(horizon, exog, exog_forecasts), n)

    def _diag(self, r, n):
        c = self.config
        Y = [f'y{h}' for h in range(24)]
        C = [f'c{h}' for h in range(24)] if 'c0' in r else Y
        qs = sorted({int(k[1:].split('_')[0]) for k in r.columns if k[:1] == 'q' and '_' in k})
        rows = []
        for _, x in r.sort_values('lead').iterrows():
            L = int(x.lead)
            d = dict(date=x.date, lead_day=L, issue_date=x.issue_date, status=x.status, engine=x.engine,
                     component='regression' if L < c.switch_lead else 'ewma_profile',
                     daily_total=float(np.sum(x[Y].to_numpy(float))),
                     daily_total_continuous=float(np.sum(x[C].to_numpy(float))))
            est = self._est_a if x.engine == 'annual' else self._est
            ctx = est._ctx.get((_ID, L)) or {}
            parts = _find(ctx, 'parts') if d['component'] == 'regression' and x.status != 'fallback' else None
            if parts is not None:
                i = np.flatnonzero(pd.DatetimeIndex(parts['dt']) == x.date)
                i = int(i[0]) if len(i) else None
            if parts is not None and i is not None and np.isfinite(parts['E'][i]):
                z = np.asarray(parts['Zb'][i], float)
                zz = z[z > 0]
                base = float(parts['Eb'][i] * z.sum())
                fits = [kv for kv in _ridge_fits(ctx) if kv[1] is not None]
                cut, mdl = max(fits, key=lambda kv: kv[0]) if fits else (pd.NaT, {'rows': 0})
                d.update(magnitude_regression=float(parts['E'][i]), magnitude_blended=float(parts['Eb'][i]),
                         residual_correction=d['daily_total_continuous'] - base,
                         shape_peak_hour=int(np.argmax(z)), shape_peak_share=float(z.max() / max(z.sum(), 1e-12)),
                         shape_entropy=float(-(zz / zz.sum() * np.log(zz / zz.sum())).sum() / np.log(24)) if len(zz) else np.nan,
                         annual_magnitude_used=bool(parts['useM'][i]), annual_shape_used=bool(parts['useS'][i]),
                         annual_weight_magnitude=float(parts['wM']), annual_weight_shape=float(parts['wS']),
                         refit_cut=pd.Timestamp(cut), train_rows=int(mdl['rows']))
            if qs and x.status in ('ok', 'ok_exog_missing'):
                lo, hi = min(qs), max(qs)
                w = sum(float(x[f'q{hi}_{p}'] - x[f'q{lo}_{p}']) for p in range(4) if f'q{hi}_{p}' in x)
                d['interval_width_rel'] = w / d['daily_total_continuous'] if d['daily_total_continuous'] > 0 else np.nan
            rows.append(d)
        cols = ['date', 'lead_day', 'issue_date', 'status', 'engine', 'component', 'daily_total',
                'daily_total_continuous', 'magnitude_regression', 'magnitude_blended', 'residual_correction',
                'shape_peak_hour', 'shape_peak_share', 'shape_entropy', 'annual_magnitude_used', 'annual_shape_used',
                'annual_weight_magnitude', 'annual_weight_shape', 'interval_width_rel', 'refit_cut', 'train_rows']
        return pd.DataFrame(rows).reindex(columns=cols)

    def exog_diagnostics(self, horizon: int = 24) -> pd.DataFrame:
        """How external inputs enter the forecasts, per lead day.

        Parameters
        ----------
        horizon : int, default=24
            Lead days 1 to ``horizon / 24`` are reported.

        Returns
        -------
        pandas.DataFrame
            Columns shared by both models: ``stage``, ``lead_day``, ``variable``, ``relevance``, ``used``, ``effect``,
            ``train_rows``. Affogato has one stage, 'regression': ``relevance`` is the absolute Spearman correlation of
            the input block's day-to-day change with the daily total's; ``used`` says whether the block is in the
            regression; ``effect`` is the change in the daily total per standard deviation of the inputs;
            ``train_rows`` counts regression rows. Extra column ``native_only``: too few issued forecasts, so the
            regression runs without external inputs. Empty (same columns) without external inputs.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        """
        self._check_fitted()
        n = _check_horizon(horizon)
        table = getattr(self, '_exog', None)
        cols = EXOG_DIAG_COLS + ['native_only']
        if table is None:
            return pd.DataFrame(columns=cols)
        rows = []
        for L in range(1, n + 1):
            fits = list(_ridge_fits(self._est._ctx.get((_ID, L)) or {}))
            if not fits:
                continue
            mdl = max(fits, key=lambda kv: kv[0])[1]
            M = self._est._arrays(self._panel.iloc[-60:], entity=_ID)['exo']
            p0, keep, info = mdl['p0'], mdl['keep'], mdl['info']
            beta = np.zeros(len(keep)); beta[keep] = mdl['beta']
            for g, name, _cont in zip(M['groups'], M['names'], M['cont']):
                ix = [p0 + c for c in g]
                rows.append(dict(stage='regression', lead_day=L, variable=name,
                                 relevance=info.get('relevance', {}).get(name, np.nan), used=bool(keep[ix].all()),
                                 effect=float(np.linalg.norm(beta[ix])), train_rows=mdl['rows'],
                                 native_only=bool(info.get('native_only', False))))
        return pd.DataFrame(rows, columns=cols)


    # ------------------------------------------------------------------ entity summary (optional)
    def describe_series(self, as_of=None, horizon=None, entity_id=None, run_id=None, additive: bool = True,
                        exog=None, exog_forecasts=None) -> dict:
        """One summary row for the series: metadata, a profile of its history and the model's own fields.

        Read-only. The columns are described in ``affogato.summary.data_dictionary()``.

        Parameters
        ----------
        as_of : timestamp, optional
            Only observations strictly before it are used. Defaults to the forecast issue boundary; for an earlier
            ``as_of`` only the history profile is filled (status 'partial'), because the fitted state belongs to the
            issue boundary.
        horizon : int, optional
            If given, the forecast diagnostics for this horizon are summarised too.
        entity_id, run_id : str, optional
            Labels stored in the row; ``run_id`` is not part of the row's key.
        additive : bool, default=True
            Whether the series' daily totals are meaningful sums (counts, volumes); stored as ``additive_target``.
        exog : pandas.DataFrame, optional
            Latest external observations (hourly), for models fitted with external inputs. Used for this call only.
        exog_forecasts : pandas.DataFrame, optional
            Latest issued forecasts of the external inputs (columns ``issued_at``, ``timestamp``, one per variable).
            Used for this call only.

        Returns
        -------
        dict

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        """
        from . import summary as _summary
        self._check_fitted()
        diag = self.forecast_diagnostics(horizon, exog, exog_forecasts) if horizon is not None else None
        self._summary_additive = additive
        return _summary.build_row(self, entity_id=entity_id, as_of=as_of, horizon=horizon, run_id=run_id, diag=diag)

    def _exog_mode(self):
        t = getattr(self, '_exog', None)
        return 'none' if t is None else ('observed+forecasts' if getattr(t, '_fc', None) is not None else 'observed')

    def _summary_parts(self):
        from . import summary as _summary
        fits = [kv for kv in _ridge_fits(self._est._ctx.get((_ID, 1)) or {}) if kv[1] is not None]
        rows = max(fits, key=lambda kv: kv[0])[1]['rows'] if fits else np.nan
        c = self.config
        return dict(model='affogato', version=__version__, preset=self._preset, config=c.to_dict(),
                    issue=self._last_day + pd.Timedelta(days=1), y=self._y, exog_mode=self._exog_mode(),
                    resolution=getattr(self, '_q', None), additive=getattr(self, '_summary_additive', True),
                    state=dict(affogato_fit_end=self._fit_end, affogato_refit_months=c.refit_months, affogato_train_rows_l1=rows,
                               affogato_alpha=c.alpha, affogato_switch_lead=c.switch_lead),
                    annual=_summary.annual_fields(getattr(self, '_annual', None), has_shape=True))

    @staticmethod
    def _summary_from_diag(d):
        okd = d.status.isin(['ok', 'ok_exog_missing'])
        l1 = d[d.lead_day == 1].iloc[0] if (d.lead_day == 1).any() else None
        tot = l1.daily_total_continuous if l1 is not None else np.nan
        return dict(fd_ok_share=float(okd.mean()),
                    fd_l1_daily_total=l1.daily_total if l1 is not None else np.nan,
                    fd_l1_residual_correction_rel=(l1.residual_correction / tot if l1 is not None and tot > 0
                                                   else np.nan),
                    fd_l1_shape_entropy=l1.shape_entropy if l1 is not None else np.nan,
                    fd_l1_interval_width_rel=l1.interval_width_rel if l1 is not None else np.nan,
                    fd_mean_interval_width_rel=float(d.interval_width_rel.mean()),
                    fd_annual_active_leads=int((d.engine == 'annual').sum()))

    # ------------------------------------------------------------------ persistence
    def save(self, path) -> Path:
        """Save the model to a directory.

        Writes ``config.json``, ``state.json`` and ``history.npz`` (no pickle). Loading refits the regression on
        the stored history up to the last refit date, which reproduces the saved model exactly.

        Parameters
        ----------
        path : str or path-like
            Target directory (created if needed).

        Returns
        -------
        pathlib.Path
            The directory written.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        """
        self._check_fitted()
        p = Path(path); p.mkdir(parents=True, exist_ok=True)
        (p / 'config.json').write_text(json.dumps({'preset': self._preset, 'overrides': self._overrides}, indent=1, default=list))
        idx = self._y.index
        (p / 'state.json').write_text(json.dumps({
            'format': 1, 'package': 'affogato', 'version': __version__, 'tz': None if idx.tz is None else str(idx.tz),
            'fit_end': self._fit_end.isoformat(), 'resolution': self._q,
            'annual': _annual_state(getattr(self, '_annual', None)),
            'holidays': None if self._holidays is None else [h.isoformat() for h in self._holidays]}, indent=1))
        u = idx.tz_convert('UTC').tz_localize(None) if idx.tz is not None else idx
        t = ((u - pd.Timestamp('1970-01-01')) // pd.Timedelta(seconds=1)).to_numpy(np.int64)
        np.savez_compressed(p / 'history.npz', t=t, v=self._y.to_numpy(float))
        ex = p / 'exog'
        if getattr(self, '_exog', None) is not None:
            ex.mkdir(exist_ok=True)
            stt = self._exog.to_state()
            (ex / 'spec.json').write_text(json.dumps(stt['spec'], indent=1))
            arr = {'obs_index': stt['obs_index']}
            arr.update({f'obs__{k}': np.asarray(v) for k, v in stt['obs'].items()})
            if stt['fc'] is not None:
                arr.update({f'fc__{k}': np.asarray(v) for k, v in stt['fc'].items()})
            for k, v in list(arr.items()):
                if v.dtype == object:
                    arr[k] = v.astype(str)
            np.savez_compressed(ex / 'data.npz', **arr)
        elif ex.exists():
            for f in ex.iterdir():
                f.unlink()
            ex.rmdir()
        return p

    @classmethod
    def load(cls, path) -> 'Affogato':
        """Load a model written by :meth:`save`.

        Parameters
        ----------
        path : str or path-like
            Directory written by :meth:`save`.

        Returns
        -------
        Affogato
            The fitted model, forecasting exactly as the saved one.
        """
        p = Path(path)
        cfg = json.loads((p / 'config.json').read_text())
        st = json.loads((p / 'state.json').read_text())
        if st.get('package') != 'affogato' or st.get('format') != 1:
            raise ValueError('not a Affogato model directory (or an unsupported format version)')
        with np.load(p / 'history.npz', allow_pickle=False) as z:
            idx = pd.DatetimeIndex(pd.to_datetime(z['t'], unit='s'))
            if st['tz']:
                idx = idx.tz_localize('UTC').tz_convert(st['tz'])
            y = pd.Series(z['v'], index=idx)
        m = cls(cfg['preset'], **{k: (tuple(v) if k == 'quantiles' else v) for k, v in cfg['overrides'].items()})
        fit_end = pd.Timestamp(st['fit_end'])
        wall = idx.tz_localize(None) if idx.tz is not None else idx
        table = None
        if (p / 'exog' / 'spec.json').exists():
            spec = json.loads((p / 'exog' / 'spec.json').read_text())
            with np.load(p / 'exog' / 'data.npz', allow_pickle=False) as z:
                obs = {k[5:]: z[k] for k in z.files if k.startswith('obs__')}
                fc = {k[4:]: z[k] for k in z.files if k.startswith('fc__')} or None
                table = ExogTable.from_state(spec, z['obs_index'], obs, fc)
        m._q = st.get('resolution')
        if st.get('annual'):
            a = dict(st['annual'])
            a['wM'], a['wS'] = tuple(a['wM']), tuple(a['wS'])
            m._annual_restore = a
        m._fit_with(y[wall < fit_end + pd.Timedelta(days=1)], st['holidays'], table)
        rest = y[wall >= fit_end + pd.Timedelta(days=1)]
        if len(rest):
            m.update(rest, refit=False)
        return m

    def _fit_with(self, y, holidays, table):
        self._y = y.sort_index()
        self._holidays = None if holidays is None else sorted({pd.Timestamp(h).normalize() for h in holidays})
        self._exog = table
        self._refit(full=True)
        return self
