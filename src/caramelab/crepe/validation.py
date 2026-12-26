"""Input contract shared by crepe and affogato (this file is identical in both packages).

A series is hourly, non-negative and indexed by time. It is turned into local calendar days with 24 hourly slots
(slot h = the hour starting at local h:00). Rules:

* Timestamps must sit on whole hours; duplicates, sub-hourly or irregular stamps raise ``ValueError``.
* Time-zone-aware input is read in its own zone's wall clock. On the spring-forward day the skipped local hour is a
  slot with value 0 (it does not exist); on the fall-back day both copies of the repeated hour are summed into one
  slot. Naive input is taken as wall-clock time with 24 hours every day.
* A day is usable only when every real hour of it is present. Missing hours (NaN or absent stamps) make the whole day
  missing; nothing is ever filled in.
* Values must be finite and >= 0 (NaN marks a missing hour); infinities or negative values raise ``ValueError``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HOURS = [f'h{h}' for h in range(24)]


class InputError(ValueError):
    """Raised when a series breaks the input contract."""


def as_series(y, timestamps=None, name='value') -> pd.Series:
    """Accept a pandas Series with a DatetimeIndex, or a 1-D array with explicit ``timestamps``."""
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise InputError('pass a Series, or a one-column DataFrame; use forecast_many() for several series')
        y = y.iloc[:, 0]
    if not isinstance(y, pd.Series):
        if timestamps is None:
            raise InputError('a NumPy array needs timestamps=... (one per value)')
        y = pd.Series(np.asarray(y), index=pd.DatetimeIndex(timestamps), name=name)
    elif timestamps is not None:
        raise InputError('timestamps= is only for arrays; a Series already carries its index')
    if not isinstance(y.index, pd.DatetimeIndex):
        raise InputError('the series index must be a DatetimeIndex')
    if len(y) == 0:
        raise InputError('the series is empty')
    try:
        v = pd.to_numeric(y, errors='raise').astype(float)
    except (TypeError, ValueError) as e:
        raise InputError(f'values must be numeric: {e}') from None
    if np.isinf(v.to_numpy()).any():
        raise InputError('values contain infinity')
    if (v.to_numpy()[np.isfinite(v.to_numpy())] < 0).any():
        raise InputError('values must be non-negative (negative values found)')
    return v


def to_days(y, timestamps=None) -> tuple[pd.DataFrame, dict]:
    """Hourly series -> (days, info). ``days`` has columns date, h0..h23 for every local day from the first to the last
    observed day, NaN rows for incomplete days. ``info`` has tz, n_days, n_complete, incomplete (list of dates)."""
    v = as_series(y, timestamps).sort_index()
    idx = v.index
    if idx.has_duplicates:
        dup = idx[idx.duplicated()][:3]
        raise InputError(f'duplicate timestamps, e.g. {[str(t) for t in dup]}')
    tz = idx.tz
    wall = idx.tz_localize(None) if tz is not None else idx
    if ((wall.minute != 0) | (wall.second != 0) | (wall.microsecond != 0) | (wall.nanosecond != 0)).any():
        raise InputError('timestamps must be on whole hours; aggregate sub-hourly data to hourly totals first')
    first, last = wall.min().normalize(), wall.max().normalize()
    days = pd.date_range(first, last, freq='D')
    # expected number of real instants per (day, slot): 1 normally, 0 for a skipped hour, 2 for a repeated hour
    if tz is not None:
        grid = pd.date_range(pd.Timestamp(first).tz_localize(tz, ambiguous=True, nonexistent='shift_forward'),
                             pd.Timestamp(last + pd.Timedelta(days=1)).tz_localize(tz, ambiguous=True, nonexistent='shift_forward'),
                             freq='h', inclusive='left')
        gw = grid.tz_localize(None)
        exp = pd.Series(1, index=pd.MultiIndex.from_arrays([gw.normalize(), gw.hour])).groupby(level=[0, 1]).sum()
    else:
        exp = None
    obs = pd.DataFrame({'date': wall.normalize(), 'hour': wall.hour, 'v': v.to_numpy()})
    tot = obs.groupby(['date', 'hour']).v.sum(min_count=1)
    cnt = obs.assign(ok=np.isfinite(obs.v)).groupby(['date', 'hour']).ok.sum()
    full = pd.MultiIndex.from_product([days, range(24)], names=['date', 'hour'])
    tot = tot.reindex(full)
    cnt = cnt.reindex(full).fillna(0)
    need = exp.reindex(full).fillna(0) if exp is not None else pd.Series(1, index=full)
    val = np.where(need.to_numpy() == 0, 0.0, np.where(cnt.to_numpy() >= need.to_numpy(), tot.to_numpy(), np.nan))
    Y = val.reshape(len(days), 24)
    bad = ~np.isfinite(Y).all(1)
    Y[bad] = np.nan
    out = pd.DataFrame(Y, columns=HOURS)
    out.insert(0, 'date', days)
    info = dict(tz=None if tz is None else str(tz), n_days=len(days), n_complete=int((~bad).sum()),
                incomplete=[d.date().isoformat() for d in days[bad]])
    return out, info


def slot_times(dates, tz=None) -> pd.DataFrame:
    """Timestamps for the 24 slots of each local day. With a time zone, the skipped hour is dropped and a repeated hour
    is stamped at its first occurrence (its slot holds both copies). Returns date, slot, timestamp."""
    d = pd.DatetimeIndex(dates)
    rows = pd.DataFrame({'date': np.repeat(d, 24), 'slot': np.tile(np.arange(24), len(d))})
    naive = rows.date + pd.to_timedelta(rows.slot, unit='h')
    if tz is None:
        rows['timestamp'] = naive
        return rows
    ts = pd.DatetimeIndex(naive).tz_localize(tz, ambiguous=np.ones(len(naive), bool), nonexistent='NaT')
    rows['timestamp'] = ts
    return rows[rows.timestamp.notna()].reset_index(drop=True)


def long_to_series(df, id_col='id', time_col='timestamp', value_col='value') -> dict:
    """Long format (one row per entity and hour) -> {entity: Series}."""
    miss = {id_col, time_col, value_col} - set(df.columns)
    if miss:
        raise InputError(f'missing columns: {sorted(miss)}')
    out = {}
    for k, g in df.groupby(id_col, sort=True):
        out[k] = pd.Series(g[value_col].to_numpy(), index=pd.DatetimeIndex(g[time_col]), name=value_col)
    return out
