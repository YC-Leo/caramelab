"""External inputs (exogenous variables): data contract, information rule and feature views.

Shared, unchanged, by the affogato and crepe packages.

Data contract
-------------
``exog``            hourly observations, a DataFrame indexed by timestamps (same time-zone convention as the target;
                    time-zone-aware inputs are converted to the target's time zone), one column per variable. Used for
                    each variable's observed history and, for variables known in advance (``source='known'``), also
                    for future values.
``exog_forecasts``  issued forecasts, a DataFrame with columns ``issued_at`` (the day the forecast was issued),
                    ``timestamp`` (the hour it is for) and one column per variable. Several issues of the same hour
                    are allowed (forecast vintages).

Information rule (no look-ahead)
--------------------------------
A forecast for day t at lead L (made at the end of day t - L) may use, for variables with ``source='forecast'``,
only values with ``issued_at <= t - L``: the latest such issue for each hour (so an older issue fills a missing
newer one). Observations are used only up to day t - L. If no eligible forecast exists, the day's external inputs
are missing; each model documents what it then does (both flag the forecast ``ok_exog_missing``).

Variables
---------
``exog_variables`` maps a column name to its kind (a plain list means all ``continuous`` / ``forecast``):
    type   'continuous'  daily mean; features: level, change vs the last 7 observed days, hinges at the training
                         quartiles (a piecewise-linear response, e.g. different effects of cold and warm days)
           'binary'      daily maximum (0 / 1)
           'categorical' daily most frequent category, one-hot (categories seen in training)
           'cyclical'    daily mean mapped to sine / cosine of 2 pi value / period (needs ``period``)
    source 'forecast'    future values come from ``exog_forecasts`` (issued forecasts, vintage rule above)
           'known'       future values are known exactly in advance and are read from ``exog``
Calendar: when holidays are given and the calendar block is on, flags holiday, day before, day after and bridge day
(a Friday after or Monday before a holiday) are added as one more block.

Only 'continuous' weather-type variables and the calendar block were validated on real data; the other types follow
the same mechanism.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from .validation import InputError

TYPES = ('continuous', 'binary', 'categorical', 'cyclical')
SOURCES = ('forecast', 'known')
CAL_KEYS = ('holiday', 'pre', 'post', 'bridge')


@dataclass
class Variable:
    name: str
    type: str = 'continuous'
    source: str = 'forecast'
    period: float | None = None

    def check(self):
        if self.type not in TYPES:
            raise InputError(f'variable {self.name!r}: type must be one of {TYPES}')
        if self.source not in SOURCES:
            raise InputError(f'variable {self.name!r}: source must be one of {SOURCES}')
        if self.type == 'cyclical' and not (self.period and self.period > 0):
            raise InputError(f'variable {self.name!r}: a cyclical variable needs period > 0')
        return self


def parse_variables(variables, columns=()):
    if variables is None:
        variables = list(columns)
    if isinstance(variables, (list, tuple)):
        variables = {v: {} for v in variables}
    out = []
    for name, spec in dict(variables).items():
        spec = {'type': spec} if isinstance(spec, str) else dict(spec or {})
        out.append(Variable(name=str(name), **spec).check())
    if not out:
        raise InputError('no external variables given')
    return out


def calendar_flags(days, holidays):
    """holiday / pre / post / bridge flags for local days (holidays: iterable of dates)."""
    d = pd.DatetimeIndex(days)
    hol = pd.DatetimeIndex(sorted({pd.Timestamp(h).normalize() for h in holidays}))
    h = d.isin(hol)
    pre = (d + pd.Timedelta(days=1)).isin(hol) & ~h
    post = (d - pd.Timedelta(days=1)).isin(hol) & ~h
    dow = d.day_of_week
    bridge = (((dow == 4) & post) | ((dow == 0) & pre)) & ~h
    return np.c_[h, pre, post, bridge].astype(float)


def _wall(idx, tz=None):
    """Local wall-clock time of the target series (tz-aware input is converted to the target's time zone first)."""
    idx = pd.DatetimeIndex(idx)
    if idx.tz is None:
        return idx
    return (idx.tz_convert(tz) if tz is not None else idx).tz_localize(None)


def _check_frame(df, what, tz):
    if not isinstance(df, pd.DataFrame):
        raise InputError(f'{what} must be a pandas DataFrame')
    return df


def _epoch_s(t):
    """Whole seconds since 1970-01-01 of naive timestamps (same result on every supported pandas version)."""
    t = pd.DatetimeIndex(t)
    return np.asarray((t - pd.Timestamp('1970-01-01')) // pd.Timedelta(seconds=1), dtype=np.int64)


def _pivot(s, days):
    """Hourly values of a wall-clock-indexed series as (len(days), 24); the last value wins on repeated hours."""
    days = pd.DatetimeIndex(days)
    s = s[~s.index.duplicated(keep='last')]
    day, hour = s.index.normalize(), s.index.hour
    out = np.full((len(days), 24), np.nan)
    pos = days.get_indexer(day)
    m = pos >= 0
    out[pos[m], np.asarray(hour)[m]] = s.to_numpy(float)[m]
    return out


class ExogTable:
    """External inputs of one series, turned into per-lead daily feature matrices."""

    def __init__(self, variables, exog=None, exog_forecasts=None, holidays=None, calendar=True, tz=None):
        cols = list(exog.columns) if isinstance(exog, pd.DataFrame) else []
        self.variables = parse_variables(variables, cols)
        self.tz = tz
        self.calendar = bool(calendar and holidays is not None)
        self.holidays = None if holidays is None else sorted({pd.Timestamp(h).normalize() for h in holidays})
        self._obs = None
        self._fc = None
        self._cache = {}
        self.add(exog, exog_forecasts)
        names = [v.name for v in self.variables]
        for v in self.variables:
            if v.name not in self._obs_cols():
                raise InputError(f'variable {v.name!r} has no observed history: add a column {v.name!r} to exog')
            if v.source == 'forecast' and (self._fc is None or v.name not in self._fc.columns):
                raise InputError(f'variable {v.name!r} has source="forecast" but exog_forecasts has no column for it '
                                 '(declare it source="known" if its future values are known exactly)')
        self.names = names
        self.frozen_ = None

    # ------------------------------------------------------------------ data
    def _obs_cols(self):
        return [] if self._obs is None else list(self._obs.columns)

    def add(self, exog=None, exog_forecasts=None):
        """Append (or overwrite) observations and issued forecasts. Returns self; ``self.earliest_change`` is the
        earliest local day whose inputs this call added or changed (None when nothing was given)."""
        self._cache = {}
        first = []
        if exog is not None:
            exog = _check_frame(exog, 'exog', self.tz)
            if not isinstance(exog.index, pd.DatetimeIndex):
                raise InputError('exog must be indexed by timestamps (a DatetimeIndex)')
            if (exog.index.tz is None) != (self.tz is None):
                raise InputError('exog must use the same time-zone convention as the target series')
            e = exog.copy()
            e.index = _wall(e.index, self.tz)
            if len(e):
                first.append(e.index.min().normalize())
            self._obs = e if self._obs is None else e.combine_first(self._obs)
            self._obs = self._obs[~self._obs.index.duplicated(keep='last')].sort_index()
        if exog_forecasts is not None:
            f = _check_frame(exog_forecasts, 'exog_forecasts', self.tz)
            miss = {'issued_at', 'timestamp'} - set(f.columns)
            if miss:
                raise InputError(f'exog_forecasts needs columns issued_at and timestamp (missing {sorted(miss)})')
            f = f.copy()
            ts = pd.DatetimeIndex(f['timestamp'])
            if (ts.tz is None) != (self.tz is None):
                raise InputError('exog_forecasts timestamps must use the same time-zone convention as the target series')
            f['timestamp'] = _wall(ts, self.tz)
            iss = pd.DatetimeIndex(f['issued_at'])
            f['issued_at'] = _wall(iss, self.tz).normalize()
            if len(f):
                first.append(min(f['issued_at'].min(), f['timestamp'].min().normalize()))
            if (f['issued_at'] > f['timestamp'].dt.normalize()).any():
                raise InputError('exog_forecasts has rows issued after the day they are for (issued_at > timestamp day)')
            self._fc = f if self._fc is None else pd.concat([self._fc, f]).drop_duplicates(
                ['issued_at', 'timestamp'], keep='last')
        self.earliest_change = min(first) if first else None
        return self

    def _daily_obs(self, v):
        key = ('daily_obs', v.name)
        if key not in self._cache:
            self._cache[key] = self._daily_obs_raw(v)
        return self._cache[key]

    def _daily_obs_raw(self, v):
        s = self._obs[v.name]
        day = s.index.normalize()
        if v.type == 'continuous' or v.type == 'cyclical':
            return pd.to_numeric(s, errors='coerce').groupby(day).mean()
        if v.type == 'binary':
            return pd.to_numeric(s, errors='coerce').groupby(day).max()
        return s.groupby(day).agg(lambda x: x.dropna().mode().iloc[0] if x.notna().any() else np.nan)

    def _latest(self, v, L):
        """Hourly values of v from the latest issue with lag >= L days (one value per hour), or None."""
        key = ('latest', v.name, L)
        if key not in self._cache:
            f = self._fc[['issued_at', 'timestamp', v.name]].dropna(subset=[v.name])
            lag = (f['timestamp'].dt.normalize() - f['issued_at']).dt.days
            f = f.assign(lag=lag)[lag >= L]
            self._cache[key] = None if f.empty else \
                f.sort_values('lag', kind='stable').drop_duplicates('timestamp', keep='first').set_index('timestamp')[v.name]
        return self._cache[key]

    def _daily_at_lead(self, v, days, L):
        """Daily value of each target day as known L days earlier."""
        if v.source == 'known':
            return self._daily_obs(v).reindex(days)
        key = ('daily_lead', v.name, L)
        if key not in self._cache:
            s = self._latest(v, L)
            self._cache[key] = None if s is None else self._daily_agg(v, s)
        d = self._cache[key]
        return pd.Series(np.nan, index=days) if d is None else d.reindex(days)

    @staticmethod
    def _daily_agg(v, s):
        day = s.index.normalize()
        if v.type in ('continuous', 'cyclical'):
            d = pd.to_numeric(s, errors='coerce').groupby(day).mean()
        elif v.type == 'binary':
            d = pd.to_numeric(s, errors='coerce').groupby(day).max()
        else:
            d = s.groupby(day).agg(lambda x: x.mode().iloc[0])
        return d

    def hourly_obs(self, v, days):
        """Observed hourly values (len(days), 24) of variable v on local days (NaN where missing)."""
        s = pd.to_numeric(self._obs[v.name], errors='coerce')
        return _pivot(s, days)

    def hourly_at_lead(self, v, days, L):
        """Hourly values (len(days), 24) of variable v as known L days before each day: the latest issue with
        issued_at <= day - L for each hour ('known' variables: the observed values)."""
        if v.source == 'known':
            return self.hourly_obs(v, days)
        s = self._latest(v, L)
        if s is None:
            return np.full((len(days), 24), np.nan)
        return _pivot(pd.to_numeric(s, errors='coerce'), days)

    # ------------------------------------------------------------------ features
    def freeze(self, train_end):
        """Fix training statistics (hinge quartiles, categories) on observations up to train_end."""
        st = {}
        for v in self.variables:
            d = self._daily_obs(v)
            d = d[d.index <= pd.Timestamp(train_end)]
            if v.type == 'continuous':
                x = d.to_numpy(float)
                x = x[np.isfinite(x)]
                if len(x) < 10:
                    raise InputError(f'variable {v.name!r}: fewer than 10 observed days before the training end')
                st[v.name] = dict(q=np.quantile(x, [.25, .5, .75]).tolist())
            elif v.type == 'categorical':
                st[v.name] = dict(categories=sorted(map(str, d.dropna().unique())))
        self.frozen_ = st
        return self

    def features(self, days, L):
        """(X (n, p), groups (column lists per block), block names, continuous-block flags) for target days at lead L."""
        if self.frozen_ is None:
            raise RuntimeError('ExogTable.freeze(train_end) must be called first')
        days = pd.DatetimeIndex(days)
        n = len(days)
        cols, groups, names, cont = [], [], [], []
        c = 0
        if self.calendar:
            cols.append(calendar_flags(days, self.holidays))
            groups.append(list(range(c, c + 4))); names.append('calendar'); cont.append(False); c += 4
        for v in self.variables:
            tgt = self._daily_at_lead(v, days, L)
            if v.type == 'continuous':
                t = tgt.to_numpy(float)
                obs = self._daily_obs(v).reindex(pd.date_range(days[0] - pd.Timedelta(days=L + 7), days[-1]))
                o = obs.to_numpy(float)
                off = L + 7
                rec = np.full(n, np.nan)
                for i in range(n):
                    w = o[i + off - L - 6:i + off - L + 1]          # observed days t-L-6 .. t-L
                    w = w[np.isfinite(w)]
                    rec[i] = w.mean() if len(w) else np.nan
                q = self.frozen_[v.name]['q']
                block = np.column_stack([t, t - rec] + [np.maximum(0, t - qq) for qq in q])
            elif v.type == 'binary':
                block = tgt.to_numpy(float)[:, None]
            elif v.type == 'cyclical':
                a = 2 * np.pi * tgt.to_numpy(float) / v.period
                block = np.c_[np.sin(a), np.cos(a)]
            else:
                cats = self.frozen_[v.name]['categories'][1:]
                s = tgt.astype(object)
                block = np.column_stack([(s.astype(str) == k).to_numpy(float) for k in cats]) if cats else np.zeros((n, 0))
                block[s.isna().to_numpy()] = np.nan
            if block.shape[1]:
                cols.append(block)
                groups.append(list(range(c, c + block.shape[1]))); names.append(v.name); cont.append(v.type == 'continuous')
                c += block.shape[1]
        X = np.column_stack(cols) if cols else np.zeros((n, 0))
        return X, groups, names, cont

    # ------------------------------------------------------------------ persistence
    def to_state(self):
        obs = self._obs
        fc = self._fc
        return dict(
            spec=dict(variables=[asdict(v) for v in self.variables], tz=self.tz, calendar=self.calendar,
                      holidays=None if self.holidays is None else [h.isoformat() for h in self.holidays],
                      frozen=self.frozen_),
            obs_index=_epoch_s(obs.index),
            obs={k: obs[k].to_numpy() for k in obs.columns},
            fc=None if fc is None else dict(issued=_epoch_s(fc['issued_at']), ts=_epoch_s(fc['timestamp']),
                                            **{k: fc[k].to_numpy() for k in fc.columns if k not in ('issued_at', 'timestamp')}))

    @classmethod
    def from_state(cls, spec, obs_index, obs, fc):
        t = cls.__new__(cls)
        t.variables = [Variable(**v) for v in spec['variables']]
        t.names = [v.name for v in t.variables]
        t.tz, t.calendar = spec['tz'], spec['calendar']
        t.holidays = None if spec['holidays'] is None else [pd.Timestamp(h) for h in spec['holidays']]
        t.frozen_ = spec['frozen']
        t._obs = pd.DataFrame(obs, index=pd.DatetimeIndex(pd.to_datetime(obs_index, unit='s')))
        t._fc = None if fc is None else pd.DataFrame({'issued_at': pd.to_datetime(fc.pop('issued'), unit='s'),
                                                      'timestamp': pd.to_datetime(fc.pop('ts'), unit='s'), **fc})
        t._cache = {}
        return t
