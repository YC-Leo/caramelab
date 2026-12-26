"""The Crepe estimator: fit / predict / update / save / load on one hourly series."""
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
from . import annual as _annual
from .config import CrepeConfig
from .validation import HOURS, InputError, as_series, slot_times, to_days
from ._engine.engine import SeriesReplay
from ._engine.conditioning import Correction, RetrievalTerm
from .exog import ExogTable
from .resolution import infer_resolution, quantize_band, quantize_days
from .scenarios import validate_scenario_coverage, weighted_scenario_bounds

MAX_HORIZON = 168         # hours: lead days 1-7
EXOG_DIAG_COLS = ['stage', 'lead_day', 'variable', 'relevance', 'used', 'effect', 'train_rows']

_GATES_OFF = dict(use_age_gate=False, age_halflife=180., use_season_gate=False, season_bandwidth=60.,
                  use_reliability_gate=False, reliability_lambda=1., use_drift_gate=False)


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


def term_vars(table):
    """Retrieval variables in the order the retrieval term holds them: continuous first, then day-level ones."""
    chosen = [v for v in table.variables if v.name in table.retrieval]
    return [v for v in chosen if v.type == 'continuous'] + [v for v in chosen if v.type != 'continuous']


def _annual_state(st):
    if not st:
        return None
    rep = [{k: (v.item() if hasattr(v, 'item') else v) for k, v in r.items()} for r in st['report']]
    return dict(w=list(st['w']), report=rep, established_at=st['established_at'], mode=st.get('mode'),
                n_days=st.get('n_days', 0))



class NotFittedError(RuntimeError, _SkNotFittedError):
    """Raised when a model is used before ``fit``.

    It is also an instance of ``sklearn.exceptions.NotFittedError`` (and so of ``ValueError`` and
    ``AttributeError``) and of ``RuntimeError``, so either kind of ``except`` clause catches it.
    """

def _check_horizon(horizon):
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)):
        raise ValueError('horizon must be an integer number of hours')
    if horizon <= 0 or horizon % 24 or horizon > MAX_HORIZON:
        raise ValueError(f'horizon must be a whole number of days up to {MAX_HORIZON} hours (24, 48, ..., 168; '
                         f'got {horizon})')
    return int(horizon) // 24


class ForecastBundle(NamedTuple):
    """Result of ``Crepe.predict_bundle``: three results of one forecast computation.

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


class Crepe:
    """Forecast a non-negative hourly series by retrieving what followed similar past days.

    Crepe describes the days before the forecast origin at several resolutions (the last 28 days in weekly
    blocks, the last 7 days, the last day), finds the past moments whose preceding days looked most alike, and
    averages what happened next. Forecasts are issued at a local day boundary for whole days, 1 to 7 days ahead.

    Parameters
    ----------
    preset : {'default', 'level_shift'}, default='default'
        Starting configuration (see ``PRESETS`` and the model guide).
    **params
        Any field of :class:`CrepeConfig`, overriding the preset.

    Attributes
    ----------
    config : CrepeConfig
        The validated configuration in use.

    See Also
    --------
    caramelab.affogato.Affogato : Forecasts daily totals and hourly shapes separately.

    Notes
    -----
    :meth:`fit` estimates no coefficients: it builds the normalised context representations and the library of
    past continuations. :meth:`update` adds newer data; prediction methods never change the model. Results are
    deterministic.

    Examples
    --------
    >>> from caramelab.crepe import Crepe
    >>> model = Crepe().fit(y)             # y: hourly pandas Series with a DatetimeIndex
    >>> tomorrow = model.predict(horizon=24, scenarios=True)
    """

    def __init__(self, preset: str = 'default', **params):
        self._preset = preset
        self._overrides = dict(params)
        self.config = CrepeConfig.from_preset(preset, **params)

    # ------------------------------------------------------------------ parameters
    def get_params(self, deep: bool = True) -> dict:
        """Parameters of the model: the preset and every field of :class:`CrepeConfig`.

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

    def set_params(self, **params) -> 'Crepe':
        """Change parameters; a fitted model must be fitted again afterwards.

        Parameters
        ----------
        **params
            ``preset`` and/or any field of :class:`CrepeConfig`. Changing the preset drops earlier overrides.

        Returns
        -------
        Crepe
            The model itself, unfitted.

        Raises
        ------
        ValueError
            If a name is unknown or a value is invalid.
        """
        preset = params.pop('preset', self._preset)
        over = {**(self._overrides if preset == self._preset else {}), **params}
        self.config = CrepeConfig.from_preset(preset, **over)
        self._preset, self._overrides = preset, over
        for a in ('_cut', '_exog', '_xcache', '_xB'):
            self.__dict__.pop(a, None)
        return self

    def __repr__(self):
        base = CrepeConfig.from_preset(self._preset)
        over = ', '.join(f'{k}={v!r}' for k, v in self._overrides.items()
                         if getattr(base, k) != getattr(self.config, k))
        return f"Crepe(preset={self._preset!r}{', ' + over if over else ''})"

    # ------------------------------------------------------------------ fitting
    def fit(self, y, timestamps=None, holidays=None, exog=None, exog_forecasts=None, exog_variables=None,
            retrieval_variables=None) -> 'Crepe':
        """Build the library of past continuations from an hourly series.

        Parameters
        ----------
        y : pandas.Series or array-like
            Non-negative hourly values: a Series with a DatetimeIndex, or a 1-D array together with ``timestamps``.
        timestamps : array-like, optional
            One timestamp per value when ``y`` is an array.
        holidays : array-like of dates, optional
            Past and future holiday dates, treated as Sundays by calendar matching and used by the correction's
            calendar flags (``exog_calendar``).
        exog : pandas.DataFrame, optional
            Hourly observations of external inputs (see ``crepe.exog`` for the data contract).
        exog_forecasts : pandas.DataFrame, optional
            Issued forecasts of the external inputs: columns ``issued_at``, ``timestamp`` and one per variable.
        exog_variables : list of str or dict, optional
            The external variables to use: column names, or a dict name -> {'type': ..., 'source': ...}. Every
            variable feeds the level correction. With external inputs, fit also forecasts the past
            ``exog_backtest_days`` to train that correction (about a second per series). Without external inputs the
            model is exactly the univariate model.
        retrieval_variables : list of str, optional
            Continuous variables compared in retrieval (default: all continuous variables; temperature alone is the
            validated setting).

        Returns
        -------
        Crepe
            The fitted model.

        Raises
        ------
        InputError
            If the series or the external inputs break the input contract.
        """
        y = as_series(y, timestamps)
        table = None
        if exog is not None or exog_forecasts is not None or exog_variables is not None:
            if exog is None:
                raise InputError('external inputs need exog= (observed history of each variable)')
            tz = None if y.index.tz is None else str(y.index.tz)
            table = ExogTable(exog_variables, exog, exog_forecasts, holidays=holidays,
                              calendar=self.config.exog_calendar, tz=tz)
            cont = [v.name for v in table.variables if v.type == 'continuous']
            names = cont if retrieval_variables is None else list(retrieval_variables)
            known = [v.name for v in table.variables]
            bad = [n for n in names if n not in known]
            if bad:
                raise InputError(f'retrieval_variables must be variables of exog_variables (not {bad})')
            table.retrieval = names
        elif retrieval_variables is not None:
            raise InputError('retrieval_variables needs external inputs (exog=...)')
        self._q = _resolve_resolution(self.config, y)
        return self._fit_with(y, holidays, table)

    def _fit_with(self, y, holidays, table, cut=None, cuts=None):
        self._y = y.sort_index()
        self._holidays = None if holidays is None else sorted({pd.Timestamp(h).normalize() for h in holidays})
        self._exog = table
        self._xB = {}
        self._prepare(refit=True)
        if cut is not None:
            self._cut = pd.Timestamp(cut)
        if table is not None:
            if cuts is not None:
                self._xcuts = [pd.Timestamp(c) for c in cuts]
            else:
                back = self._cut - pd.Timedelta(days=self.config.exog_backtest_days)
                self._xcuts = list(pd.date_range(back, self._cut - pd.Timedelta(days=1), freq='QS')) + [self._cut]
            table.freeze(self._cut - pd.Timedelta(days=1))
        self.__dict__.pop('_xcache', None)
        self._setup_annual()
        return self

    def update(self, y_new, timestamps=None, refit=None, exog=None, exog_forecasts=None) -> 'Crepe':
        """Add newer observations; the library grows with them.

        Feature normalisation is re-estimated when ``refit=True``, or with ``refit=None`` once ``refit_months`` have
        passed since the last fit.

        Parameters
        ----------
        y_new : pandas.Series or array-like
            Observations after the current history.
        timestamps : array-like, optional
            One timestamp per value when ``y_new`` is an array.
        refit : bool, optional
            Force (True) or prevent (False) re-normalisation; None follows the schedule.
        exog, exog_forecasts : pandas.DataFrame, optional
            Newer external observations and issued forecasts (models fitted with external inputs).

        Returns
        -------
        Crepe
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
            ch = self._exog.earliest_change
            if ch is not None and ch <= self._last_day:      # inputs for already-forecast days: recompute the backtest
                self._xB = {}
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
        due = last >= self._cut + pd.DateOffset(months=self.config.refit_months) - pd.Timedelta(days=1)
        old_cut = self._cut
        self._prepare(refit=bool(refit) if refit is not None else bool(due))
        if self._cut != old_cut:
            self._setup_annual()
        return self

    # ------------------------------------------------------------------ annual memory
    def _setup_annual(self):
        """Annual memory weights at a fit or refit: forced, restored from a saved model, kept from the last
        establishment (until annual_reestablish_months have passed) or established now. 'off': none."""
        c = self.config
        if c.annual_memory == 'off':
            self._annual = None
            return
        prev = getattr(self, '_annual', None)
        if c.annual_memory == 'force':
            st = dict(w=_annual.expand7(c.annual_weight), report=[], established_at=None, mode='force', n_days=0)
        elif getattr(self, '_annual_restore', None) is not None:
            st, self._annual_restore = self._annual_restore, None
        elif prev is not None and prev.get('established_at') and pd.Timestamp(prev['established_at']) + pd.DateOffset(
                months=c.annual_reestablish_months) > self._cut:
            st = prev
        else:
            st = _annual.establish(self)
            st['mode'] = 'auto'
        self._annual = st
        self.__dict__.pop('_xcache', None)

    def _annual_w(self):
        st = getattr(self, '_annual', None)
        return st['w'] if st is not None and any(x > 0 for x in st['w']) else None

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

    def _prepare(self, refit):
        days, info = to_days(self._y)
        ok = np.isfinite(days[HOURS].to_numpy()).all(1)
        if not ok.any():
            raise InputError('no complete day in the series: Crepe needs whole days of hourly values')
        last = days.date[ok].max()
        self._days = days[days.date <= last].reset_index(drop=True)
        self._info, self._last_day = info, last
        if refit or not hasattr(self, '_cut'):
            self._cut = last + pd.Timedelta(days=1)
            if getattr(self, '_exog', None) is not None and hasattr(self, '_xcuts'):
                if self._cut > self._xcuts[-1]:
                    self._xcuts.append(self._cut)
                self._exog.freeze(self._cut - pd.Timedelta(days=1))
        self.__dict__.pop('_xcache', None)

    def __sklearn_tags__(self):
        """scikit-learn estimator tags (scikit-learn >= 1.6): a forecaster that must be fitted before use."""
        from sklearn.utils import Tags, TargetTags
        return Tags(estimator_type=None, target_tags=TargetTags(required=True), requires_fit=True)

    def __sklearn_is_fitted__(self) -> bool:
        """True once ``fit`` has run (used by ``sklearn.utils.validation.check_is_fitted``)."""
        return hasattr(self, '_cut')

    def _check_fitted(self):
        if not self.__sklearn_is_fitted__():
            raise NotFittedError('this Crepe model is not fitted: call fit(y) first')

    # ------------------------------------------------------------------ prediction
    def _params(self, annual=None):
        """Engine parameters; annual = per-lead annual weights for the annual path (None = native)."""
        c = self.config
        p = dict(_GATES_OFF, resolution_weights=c.resolution_weights, n_analogues=c.n_analogues,
                 calendar_match=c.calendar_match, calendar_penalty=c.calendar_penalty,
                 holidays=None if self._holidays is None else [h for h in self._holidays],
                 reconstruction=c.reconstruction, damping_floor=c.damping_floor)
        if annual is not None:
            p.update(_annual.annual_params(c, annual))
        return p

    def _grid(self, n):
        d = self._days
        dates = pd.date_range(d.date.iloc[0], self._last_day + pd.Timedelta(days=n), freq='D')
        y = np.full((len(dates), 24), np.nan)
        y[:len(d)] = d[HOURS].to_numpy(float)
        return dates, y

    def _replay(self, y, dates, cut):
        c = self.config
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return SeriesReplay(y, dates, cut, distance=c.distance, max_missing=c.max_missing_context_days)

    def _xstate(self, table, cache, nl=2, annual=False):
        """External-conditioning state on the 7-day-padded grid: retrieval terms per refit cut, the model's own
        backtest daily totals and the level correction for lead days 1..nl. Cached until the data or the inputs
        change. Lead days are independent, so days 1-2 are identical whatever nl is."""
        c = self.config
        dates, y = self._grid(MAX_HORIZON // 24)
        E = y.sum(1)
        chosen = [v for v in table.variables if v.name in table.retrieval]
        variables = [v for v in chosen if v.type == 'continuous']
        dvars = [v for v in chosen if v.type != 'continuous']
        use_term = (variables and (c.exog_weight > 0 or c.exog_runup_weight > 0)) or \
            (dvars and c.exog_category_weight > 0)
        st = dict(dates=dates, y=y, E=E, terms={}, reps={})
        for cut in self._xcuts:
            try:
                st['reps'][cut] = self._replay(y, dates, cut)
            except ValueError:
                st['reps'][cut] = None
            st['terms'][cut] = (RetrievalTerm(table, variables, dates, cut, E, c.exog_relevance, c.exog_min_rho,
                                              day_variables=dvars) if use_term else None)
        st['corr'] = {}
        if c.exog_correction:
            p = self._params(self._annual_w() if annual else None)
            last = len(self._days) - 1
            B = {L: np.full(len(dates), np.nan) for L in range(1, nl + 1)}
            for k, cut in enumerate(self._xcuts):
                rep, term = st['reps'][cut], st['terms'][cut]
                if rep is None:
                    continue
                nxt = self._xcuts[k + 1] if k + 1 < len(self._xcuts) else dates[-1] + pd.Timedelta(days=1)
                for o in np.flatnonzero((dates >= cut) & (dates < nxt)):
                    if o > last or not rep.vc[o]:
                        continue
                    for g in range(nl):
                        if o + g > last:
                            continue
                        key = (cut, dates[o], g)
                        if key not in cache:
                            ids = rep.candidates(o, False, g)
                            if ids is None or not len(ids):
                                cache[key] = np.nan
                            else:
                                with warnings.catch_warnings():
                                    warnings.simplefilter('ignore', RuntimeWarning)
                                    f = rep.analogue_step(o, ids, p, g, self._extra(term, o, g, ids))
                                cache[key] = f['profile'].sum()
                        B[g + 1][o + g] = cache[key]
            pre = np.asarray(dates < self._cut) & np.isfinite(E)
            eps = .05 * E[pre].mean() if pre.any() else np.nan
            for L in range(1, nl + 1):
                X = table.features(dates, L)[0]
                with np.errstate(invalid='ignore', divide='ignore'):
                    r = np.log(E + eps) - np.log(np.maximum(B[L], 0) + eps)
                st['corr'][L] = Correction(r, X, L, c.exog_correction_alpha, c.exog_correction_window,
                                           c.exog_correction_min_days, c.exog_gate_window, c.exog_gate_min_days)
                st['corr'][L].X_missing = ~np.isfinite(X).all(1)
        return st

    def _extra(self, term, o, g, ids):
        if term is None:
            return None
        c, out = self.config, None
        for w, f in ((c.exog_weight, term.term), (c.exog_runup_weight, term.runup),
                     (c.exog_category_weight, term.day_term)):
            if w > 0:
                t = f(o, g, ids)
                if t is not None:
                    out = w * t if out is None else out + w * t
        return out

    def _corr_leads(self, n):
        """Lead days with a fitted correction for an n-day request: 2 for 1-2 days (the cost of 0.3), else the
        configured exog_correction_leads (built once, on the first longer request)."""
        return min(2, self.config.exog_correction_leads) if n <= 2 else self.config.exog_correction_leads

    def _xstate_for(self, exog, exog_forecasts, nl=2, annual=False):
        """External-conditioning state of the native path (annual=False) or of the annual path: each path has its
        own backtest and level correction, so a native day never uses corrections learned on annual forecasts."""
        table = self._exog
        if not hasattr(self, '_xB'):
            self._xB = {}
        xb = self._xB.setdefault(('annual', self._annual_w()) if annual else 'native', {})
        if exog is None and exog_forecasts is None:
            cache = self.__dict__.setdefault('_xcache', {})
            if (nl, annual) not in cache:
                cache[(nl, annual)] = self._xstate(table, xb, nl, annual)
            return cache[(nl, annual)]
        t = copy.deepcopy(table).add(exog, exog_forecasts)           # predict() never changes the model
        t.freeze(self._cut - pd.Timedelta(days=1))
        past = t.earliest_change is not None and t.earliest_change <= self._last_day
        # backtest totals of already-observed days do not depend on inputs for later days: reuse them
        return self._xstate(t, {} if past else dict(xb), nl, annual)

    def _raw(self, horizon, exog=None, exog_forecasts=None, scenario_coverage=None):
        self._check_fitted()
        n = _check_horizon(horizon)
        c = self.config
        table = getattr(self, '_exog', None)
        if (exog is not None or exog_forecasts is not None) and table is None:
            raise InputError('this model was fitted without external inputs: refit with fit(..., exog=...)')
        aw = self._annual_w()
        xs = self._xstate_for(exog, exog_forecasts, self._corr_leads(n)) if table is not None else None
        xa = (self._xstate_for(exog, exog_forecasts, self._corr_leads(n), annual=True)
              if table is not None and aw is not None else None)
        dates, y = (xs['dates'], xs['y']) if xs is not None else self._grid(n)
        o = len(self._days)                           # origin: the day after the last complete day
        res, why = [], None
        try:
            rep = xs['reps'][self._cut] if xs is not None else self._replay(y, dates, self._cut)
            if rep is None:
                rep = self._replay(y, dates, self._cut)
        except ValueError as e:
            rep, why = None, str(e)
        term = xs['terms'][self._cut] if xs is not None else None
        p = self._params(aw)
        for g in range(n):
            row = dict(date=dates[o + g], lead_day=g + 1, issue_date=self._last_day, status='insufficient_history')
            if rep is not None and rep.vc[o]:
                ids = rep.candidates(o, False, g)
                if ids is not None and len(ids):
                    extra = self._extra(term, o, g, ids)
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', RuntimeWarning)
                        f = rep.analogue_step(o, ids, p, g, extra)
                        pk = rep.peak_step(o, ids, f['sel'], f['w'], 'daypart', c.peak_tolerance, f['profile'], g)
                    point, low, high = f['profile'], f['lower'], f['upper']
                    status = 'ok'
                    row.update(n_candidates=int(len(ids)), ess=float(f['ess']), dispersion=float(f['disp']),
                               diversity=float(f['div']), drift=float(f['drift']), match_distance=float(f['dist']),
                               match_distance_res=[float(x) for x in f['dist_res']],
                               annual_used=bool(f['annual_used']), annual_pool=int(f.get('annual_pool', 0)),
                               annual_ess=float(f.get('annual_ess', np.nan)), annual_mass=float(f.get('annual_mass', 0.)),
                               combined_ess=float(1 / (f['w'] @ f['w'])))
                    if xs is not None:
                        missing = term is not None and not term.available(o + g, g + 1)
                        cr = (xa if f['annual_used'] else xs)['corr'].get(g + 1)
                        if cr is not None:
                            k, rh, on = cr.factor(o + g)
                            point, low, high = point * k, low * k, high * k
                            f['members'] = f['members'] * k
                            missing = missing or bool(cr.X_missing[o + g])
                            row.update(correction=k, r_hat=rh, gate_on=on)
                        if missing:
                            status = 'ok_exog_missing'
                    if scenario_coverage is not None and scenario_coverage < 1:
                        low, high = weighted_scenario_bounds(f['members'], f['w'], scenario_coverage)
                    row.update(status=status, point=point, low=low, high=high,
                               peak_hour=int(pk['peak_hour']), peak_prob=float(pk['peak_prob']),
                               confidence=float(f['conf']), members=f['members'], weights=f['w'])
            if row['status'] == 'insufficient_history' and c.fallback:
                k = np.arange(o - 1, max(-1, o - 1 - c.fallback_days), -1)
                k = k[np.isfinite(y[k]).all(1)] if len(k) else k
                if len(k):
                    fb = y[k].mean(0)
                    row.update(status='fallback', point=fb, low=np.full(24, np.nan), high=np.full(24, np.nan),
                               peak_hour=int(np.argmax(fb)), peak_prob=np.nan, confidence=np.nan)
            res.append(row)
        self._why = why
        if getattr(self, '_q', None) is not None or c.upper_bound is not None or c.lower_bound > 0:
            self._apply_resolution(res)
        return res

    def _apply_resolution(self, res):
        """Bounds and target resolution on the daily results (in place); continuous values kept in 'point_c'."""
        c, q = self.config, getattr(self, '_q', None)
        hi = np.inf if c.upper_bound is None else c.upper_bound
        X = np.array([r['point'] if r.get('point') is not None else np.full(24, np.nan) for r in res], float)
        Xc = np.where(np.isfinite(X), np.clip(X, c.lower_bound, hi), np.nan)
        if q is not None:
            st = slot_times(pd.DatetimeIndex([r['date'] for r in res]), self._info['tz'])
            valid = np.zeros(X.shape, bool)
            pos = {d: i for i, d in enumerate(pd.DatetimeIndex([r['date'] for r in res]))}
            valid[[pos[d] for d in st.date], st.slot.to_numpy()] = True
            Xq, info = quantize_days(Xc, q, c.resolution_reconcile, c.resolution_allocation, valid, c.lower_bound,
                                     c.upper_bound, [r.get('members') for r in res], [r.get('weights') for r in res])
        for i, r in enumerate(res):
            if r.get('point') is None:
                continue
            r['point_c'] = Xc[i]
            if q is None:
                r['point'] = Xc[i]
                for k in ('low', 'high'):
                    if r.get(k) is not None:
                        r[k] = np.clip(r[k], c.lower_bound, hi)
            else:
                r['point'], r['target_units'] = Xq[i], int(info['target'][i])
                if r.get('low') is not None and np.isfinite(r['low']).all():
                    r['low'], r['high'] = quantize_band(r['low'], r['high'], Xq[i], q, c.lower_bound, c.upper_bound)

    def _frame(self, res, cols):
        recs = []
        for r in res:
            for h in range(24):
                rec = dict(date=r['date'], slot=h, lead_day=r['lead_day'], issue_date=r['issue_date'], status=r['status'])
                for name, key in cols.items():
                    v = r.get(key)
                    rec[name] = float(v[h]) if v is not None else np.nan
                recs.append(rec)
        df = pd.DataFrame(recs)
        st = slot_times(pd.DatetimeIndex([r['date'] for r in res]), self._info['tz'])
        return st.merge(df, on=['date', 'slot']).sort_values('timestamp').set_index('timestamp')

    def predict(self, horizon: int = 24, exog=None, exog_forecasts=None, *, scenarios: bool = False,
                scenario_coverage=None) -> pd.DataFrame:
        """Hourly point forecasts, optionally with the range of similar past situations.

        Parameters
        ----------
        horizon : int, default=24
            Hours to forecast after the last complete day: 24, 48, ..., 168 (1 to 7 days).
        exog : pandas.DataFrame, optional
            Latest external observations (hourly), for models fitted with external inputs. Used for this call only.
        exog_forecasts : pandas.DataFrame, optional
            Latest issued forecasts of the external inputs (columns ``issued_at``, ``timestamp``, one per variable).
            Used for this call only.
        scenarios : bool, default=False
            Add ``scenario_low`` and ``scenario_high``: by default the lowest and highest retrieved continuation at
            each hour.
        scenario_coverage : float in (0, 1), optional
            With ``scenarios=True``, use the central weighted quantiles of the continuations instead. The range shows
            the spread of similar past situations; it is not a calibrated prediction interval, and a narrow range need
            not contain the point forecast.

        Returns
        -------
        pandas.DataFrame
            Indexed by timestamp, with columns ``forecast``, ``lead_day``, ``issue_date``, ``status`` and, with
            ``scenarios=True``, ``scenario_low`` and ``scenario_high``.
            ``status`` is 'ok', 'ok_exog_missing' (made with neutral values for an external input that was not
            available), 'fallback' (the model could not forecast the day; filled by the average of the last days at
            the same hour) or 'insufficient_history'.
            With a target resolution, ``forecast`` is on the grid of increments (each day's hours add up to the day's
            whole-unit total), ``forecast_continuous`` holds the unconstrained forecast and the scenario range is
            widened outwards to the grid; float64 unless ``output_dtype='Int64'``.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        """
        if scenario_coverage is not None:
            scenario_coverage = validate_scenario_coverage(scenario_coverage)
        return self._out(self._raw(horizon, exog, exog_forecasts, scenario_coverage), scenarios)

    def _out(self, res, scenarios=False):
        cols = {'forecast': 'point'}
        q = getattr(self, '_q', None)
        if q is not None:
            cols['forecast_continuous'] = 'point_c'
        if scenarios:
            cols.update(scenario_low='low', scenario_high='high')
        f = self._frame(res, cols)
        if self.config.output_dtype == 'Int64' and q is not None:
            for k in ('forecast', 'scenario_low', 'scenario_high'):
                if k in f:
                    f[k] = f[k].round().astype('Int64')
        return f[['forecast', 'lead_day', 'issue_date', 'status'] + (['forecast_continuous'] if q is not None else [])
                 + (['scenario_low', 'scenario_high'] if scenarios else [])]

    def predict_scenarios(self, horizon: int = 24, exog=None, exog_forecasts=None, *,
                          scenario_coverage=None) -> pd.DataFrame:
        """Same as ``predict(..., scenarios=True)``.

        Parameters
        ----------
        horizon : int, default=24
            Hours to forecast after the last complete day: 24, 48, ..., 168 (1 to 7 days).
        exog : pandas.DataFrame, optional
            Latest external observations (hourly), for models fitted with external inputs. Used for this call only.
        exog_forecasts : pandas.DataFrame, optional
            Latest issued forecasts of the external inputs (columns ``issued_at``, ``timestamp``, one per variable).
            Used for this call only.
        scenario_coverage : float in (0, 1), optional
            As in :meth:`predict`.

        Returns
        -------
        pandas.DataFrame

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        """
        return self.predict(horizon, exog, exog_forecasts, scenarios=True, scenario_coverage=scenario_coverage)

    def predict_bundle(self, horizon: int = 24, exog=None, exog_forecasts=None, *, scenarios: bool = False,
                       scenario_coverage=None, entity_id=None, run_id=None, additive: bool = True) -> ForecastBundle:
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
        scenarios : bool, default=False
            As in :meth:`predict`: also return ``scenario_low`` and ``scenario_high``.
        scenario_coverage : float in (0, 1), optional
            As in :meth:`predict`; the scenario fields of the diagnostics and summary then describe the narrowed range.
        entity_id, run_id : str, optional
            Labels stored in the summary.
        additive : bool, default=True
            As in :meth:`describe_series`.

        Returns
        -------
        ForecastBundle
            Named tuple ``(forecast, diagnostics, summary)``: the :meth:`predict` table (with the same
            ``scenarios`` and ``scenario_coverage``), the :meth:`forecast_diagnostics` table and the
            :meth:`describe_series` row for the same computation.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        """
        from . import summary as _summary
        if scenario_coverage is not None:
            scenario_coverage = validate_scenario_coverage(scenario_coverage)
        raw = self._raw(horizon, exog, exog_forecasts, scenario_coverage)
        diag = self._diag_from_raw(raw, horizon)
        self._summary_additive = additive
        row = _summary.build_row(self, entity_id=entity_id, horizon=horizon, run_id=run_id, diag=diag)
        return ForecastBundle(self._out(raw, scenarios), diag, row)

    def predict_peak(self, horizon: int = 24, exog=None, exog_forecasts=None) -> pd.DataFrame:
        """Peak hour of each forecast day from the independent peak branch.

        Past days whose previous day had similar day-part totals and maxima vote for their peak hour (recent days
        count more); the chosen hour maximises the vote share within +/- ``peak_tolerance`` hours.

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
            One row per day: ``lead_day``, ``date``, ``peak_time``, ``peak_hour`` (0-23, local), ``peak_confidence``
            (the winning vote share) and ``status``.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        """
        res = self._raw(horizon, exog, exog_forecasts)
        tz = self._info['tz']
        out = []
        for r in res:
            h = r.get('peak_hour')
            st = slot_times(pd.DatetimeIndex([r['date']]), tz)
            t = st.timestamp[st.slot == h].iloc[0] if h is not None and (st.slot == h).any() else pd.NaT
            out.append(dict(lead_day=r['lead_day'], date=r['date'], peak_time=t, peak_hour=h,
                            peak_confidence=r.get('peak_prob', np.nan), status=r['status']))
        return pd.DataFrame(out)

    def _forecast_from_raw(self, res):
        return self._out(res)

    def _diag_from_raw(self, res, horizon):
        return self._diag(res)

    def forecast_diagnostics(self, horizon: int = 24, exog=None, exog_forecasts=None) -> pd.DataFrame:
        """How each forecast day was built: one row per lead day.

        Runs the same computation as :meth:`predict` and never changes the model or the forecasts. The columns are
        described in ``crepe.summary.data_dictionary()``.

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
        return self._diag(self._raw(horizon, exog, exog_forecasts))

    def _diag(self, res):
        aw = self._annual_w()
        rows = []
        for r in res:
            pt, pc = r.get('point'), r.get('point_c', r.get('point'))
            tot = float(np.sum(pt)) if pt is not None else np.nan
            totc = float(np.sum(pc)) if pc is not None else np.nan
            d = dict(date=r['date'], lead_day=r['lead_day'], issue_date=r['issue_date'], status=r['status'],
                     daily_total=tot, daily_total_continuous=totc)
            for k in ('n_candidates', 'ess', 'combined_ess', 'dispersion', 'diversity', 'drift', 'match_distance',
                      'confidence', 'peak_hour', 'peak_prob', 'annual_used', 'annual_pool', 'annual_ess',
                      'annual_mass'):
                d[k] = r.get(k, np.nan)
            res_d = r.get('match_distance_res')
            for j in range(3):
                d[f'match_distance_res{j + 1}'] = res_d[j] if res_d is not None and j < len(res_d) else np.nan
            d['annual_weight'] = float(aw[r['lead_day'] - 1]) if aw is not None else 0.0
            d['exog_correction'] = r.get('correction', np.nan)
            d['exog_gate_on'] = r.get('gate_on', np.nan)
            lo, hi = r.get('low'), r.get('high')
            d['scenario_width_rel'] = (float(np.sum(np.asarray(hi) - np.asarray(lo))) / totc
                                       if lo is not None and hi is not None and totc > 0 else np.nan)
            rows.append(d)
        cols = ['date', 'lead_day', 'issue_date', 'status', 'daily_total', 'daily_total_continuous', 'n_candidates',
                'ess', 'combined_ess', 'dispersion', 'diversity', 'drift', 'match_distance', 'match_distance_res1',
                'match_distance_res2', 'match_distance_res3', 'confidence', 'peak_hour', 'peak_prob', 'annual_used',
                'annual_pool', 'annual_ess', 'annual_mass', 'annual_weight', 'exog_correction', 'exog_gate_on',
                'scenario_width_rel']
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
            ``train_rows``. Crepe has two stages. 'retrieval' has one row per lead day and retrieval variable (the same
            weights serve every lead day): ``relevance`` is the absolute Spearman correlation of the variable's daily
            mean with the daily total, ``effect`` its weight in the retrieval distance, ``used`` means weight > 0.
            'correction' has one row per corrected lead day with variable 'all' (the level correction uses every
            variable together): ``used`` means the gate is on, ``effect`` is the multiplier applied to that day,
            ``train_rows`` counts training days. Extra column ``r_hat``: the predicted log level error. Empty (same
            columns) without external inputs.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        """
        self._check_fitted()
        n = _check_horizon(horizon)
        cols = EXOG_DIAG_COLS + ['r_hat']
        if getattr(self, '_exog', None) is None:
            return pd.DataFrame(columns=cols)
        xs = self._xstate_for(None, None, self._corr_leads(n))
        term = xs['terms'][self._cut]
        rows = []
        if term is not None:
            names = [v.name for v in term_vars(self._exog)]
            rho = list(term.rho) + [np.nan] * len(term.dvars)
            w = list(term.w) + list(term.dw)
            for L in range(1, n + 1):
                rows += [dict(stage='retrieval', lead_day=L, variable=v, relevance=r, used=bool(x > 0), effect=x,
                              train_rows=np.nan, r_hat=np.nan) for v, r, x in zip(names, rho, w)]
        o = len(self._days)
        for L, cr in xs['corr'].items():
            if L > n:
                continue
            k, rh, on = cr.factor(o + L - 1)
            j = o - 1
            lo = max(0, j - cr.window + 1)
            rows.append(dict(stage='correction', lead_day=L, variable='all', relevance=np.nan, used=bool(on),
                             effect=k, train_rows=int(cr.ok[lo:j + 1].sum()), r_hat=rh))
        return pd.DataFrame(rows, columns=cols)


    # ------------------------------------------------------------------ entity summary (optional)
    def describe_series(self, as_of=None, horizon=None, entity_id=None, run_id=None, additive: bool = True,
                        exog=None, exog_forecasts=None) -> dict:
        """One summary row for the series: metadata, a profile of its history and the model's own fields.

        Read-only. The columns are described in ``crepe.summary.data_dictionary()``.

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
        c = self.config
        okd = int(np.isfinite(self._days[HOURS].to_numpy(float)).all(1).sum())
        return dict(model='crepe', version=__version__, preset=self._preset, config=c.to_dict(),
                    issue=self._last_day + pd.Timedelta(days=1), y=self._y, exog_mode=self._exog_mode(),
                    resolution=getattr(self, '_q', None), additive=getattr(self, '_summary_additive', True),
                    state=dict(crepe_cut=self._cut, crepe_library_days=okd, crepe_n_analogues=c.n_analogues),
                    annual=_summary.annual_fields(getattr(self, '_annual', None), has_shape=False))

    @staticmethod
    def _summary_from_diag(d):
        okd = d.status.isin(['ok', 'ok_exog_missing'])
        l1 = d[d.lead_day == 1].iloc[0] if (d.lead_day == 1).any() else None
        g = (lambda k: l1[k] if l1 is not None else np.nan)
        return dict(fd_ok_share=float(okd.mean()), fd_l1_daily_total=g('daily_total'), fd_l1_ess=g('ess'),
                    fd_l1_dispersion=g('dispersion'), fd_l1_match_distance=g('match_distance'),
                    fd_l1_confidence=g('confidence'), fd_l1_peak_prob=g('peak_prob'),
                    fd_l1_exog_correction=g('exog_correction'),
                    fd_mean_scenario_width_rel=float(pd.to_numeric(d.scenario_width_rel).mean()),
                    fd_annual_active_leads=int(d.annual_used.eq(True).sum()))

    # ------------------------------------------------------------------ persistence
    def save(self, path) -> Path:
        """Save the model to a directory.

        Writes ``config.json``, ``state.json`` and ``history.npz`` (no pickle). Loading rebuilds the library with the
        same normalisation cut, which reproduces the saved model exactly.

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
            'format': 1, 'package': 'crepe', 'version': __version__, 'tz': None if idx.tz is None else str(idx.tz),
            'cut': self._cut.isoformat(), 'resolution': getattr(self, '_q', None),
            'annual': _annual_state(getattr(self, '_annual', None)),
            'holidays': None if self._holidays is None else [h.isoformat() for h in self._holidays]}, indent=1))
        u = idx.tz_convert('UTC').tz_localize(None) if idx.tz is not None else idx
        t = ((u - pd.Timestamp('1970-01-01')) // pd.Timedelta(seconds=1)).to_numpy(np.int64)
        np.savez_compressed(p / 'history.npz', t=t, v=self._y.to_numpy(float))
        ex = p / 'exog'
        if getattr(self, '_exog', None) is not None:
            ex.mkdir(exist_ok=True)
            stt = self._exog.to_state()
            spec = dict(stt['spec'], retrieval=self._exog.retrieval, cuts=[c.isoformat() for c in self._xcuts])
            (ex / 'spec.json').write_text(json.dumps(spec, indent=1))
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
    def load(cls, path) -> 'Crepe':
        """Load a model written by :meth:`save`.

        Parameters
        ----------
        path : str or path-like
            Directory written by :meth:`save`.

        Returns
        -------
        Crepe
            The fitted model, forecasting exactly as the saved one.
        """
        p = Path(path)
        cfg = json.loads((p / 'config.json').read_text())
        st = json.loads((p / 'state.json').read_text())
        if st.get('package') != 'crepe' or st.get('format') != 1:
            raise ValueError('not a Crepe model directory (or an unsupported format version)')
        with np.load(p / 'history.npz', allow_pickle=False) as z:
            idx = pd.DatetimeIndex(pd.to_datetime(z['t'], unit='s'))
            if st['tz']:
                idx = idx.tz_localize('UTC').tz_convert(st['tz'])
            y = pd.Series(z['v'], index=idx)
        over = {k: (tuple(v) if k == 'resolution_weights' else v) for k, v in cfg['overrides'].items()}
        m = cls(cfg['preset'], **over)
        table, cuts = None, None
        if (p / 'exog' / 'spec.json').exists():
            spec = json.loads((p / 'exog' / 'spec.json').read_text())
            with np.load(p / 'exog' / 'data.npz', allow_pickle=False) as z:
                obs = {k[5:]: z[k] for k in z.files if k.startswith('obs__')}
                fc = {k[4:]: z[k] for k in z.files if k.startswith('fc__')} or None
                table = ExogTable.from_state(spec, z['obs_index'], obs, fc)
            table.retrieval, cuts = spec['retrieval'], spec['cuts']
        m._q = st.get('resolution')
        if st.get('annual'):
            a = dict(st['annual']); a['w'] = tuple(a['w'])
            m._annual_restore = a
        return m._fit_with(y, st['holidays'], table, cut=st['cut'], cuts=cuts)
