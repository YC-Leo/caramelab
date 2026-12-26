"""Forecast many independent series from one long-format table."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from .validation import long_to_series


def _one(args):
    key, y, horizon, preset, params, holidays, summary, run_id = args
    from .model import Affogato
    from . import summary as _summary
    from . import __version__
    m = None
    try:
        m = Affogato(preset, **params).fit(y, holidays=holidays)
        if not summary:
            return key, m.predict(horizon), None, None
        raw = m._raw(horizon)                       # one forecast computation serves both outputs
        f = m._forecast_from_raw(raw)
        row = _summary.build_row(m, entity_id=key, horizon=horizon, run_id=run_id, diag=m._diag_from_raw(raw, horizon))
        return key, f, None, row
    except Exception as e:                      # reported per series, never silently dropped
        msg = f'{type(e).__name__}: {e}'
        row = None
        if summary:
            c = m.config if m is not None else None
            try:
                c = c or Affogato(preset, **params).config
                cfg = c.to_dict()
            except Exception:
                cfg = dict(params, preset=preset)
            row = _summary.failed_row('affogato', __version__, preset, cfg, key, msg, run_id=run_id, horizon=horizon)
        return key, None, msg, row


def forecast_many(df, horizon=24, id_col='id', time_col='timestamp', value_col='value', preset='default',
                  holidays=None, n_jobs=1, errors='raise', enable_entity_summary: bool = False, run_id=None,
                  **params):
    """Fit one Affogato per series in a long table and forecast each.

    Series are independent: no information is shared between them.

    Parameters
    ----------
    df : pandas.DataFrame
        Long table with one row per series and hour.
    horizon : int, default=24
        Hours to forecast after the last complete day: 24, 48, ..., 168 (1 to 7 days).
    id_col, time_col, value_col : str
        Column names of the series id, the timestamp and the value.
    preset : str, default='default'
        Preset of every model.
    holidays : array-like of dates, optional
        Holiday dates passed to every model's ``fit``.
    n_jobs : int, default=1
        Worker processes; 1 runs in this process.
    errors : {'raise', 'skip'}, default='raise'
        With 'skip', failing series are left out and listed in ``result.attrs['errors']``.
    enable_entity_summary : bool, default=False
        Also return one summary row per series (failed series included, status 'failed' with the reason).
    run_id : str, optional
        Stored in every summary row.
    **params
        Any field of :class:`AffogatoConfig`.

    Returns
    -------
    pandas.DataFrame or tuple of pandas.DataFrame
        Forecasts with columns ``id``, ``timestamp``, ``forecast``, ``lead_day``, ``issue_date``, ``status``;
        with ``enable_entity_summary=True``, ``(forecasts, summary)`` where ``summary`` has the columns of
        ``affogato.summary.data_dictionary()`` and ``entity_id`` is the id. The forecasts are identical either way.
    """
    if errors not in ('raise', 'skip'):
        raise ValueError("errors must be 'raise' or 'skip'")
    series = long_to_series(df, id_col, time_col, value_col)
    jobs = [(k, y, horizon, preset, params, holidays, enable_entity_summary, run_id) for k, y in series.items()]
    if n_jobs == 1 or len(jobs) < 2:
        res = [_one(j) for j in jobs]
    else:
        with ProcessPoolExecutor(n_jobs) as ex:
            res = list(ex.map(_one, jobs, chunksize=max(1, len(jobs) // (4 * n_jobs))))
    out, errs, rows = [], {}, []
    for k, f, e, row in res:
        if row is not None:
            rows.append(row)
        if e is not None:
            if errors == 'raise':
                raise RuntimeError(f'series {k!r}: {e}')
            errs[k] = e
            continue
        out.append(f.reset_index().assign(**{id_col: k}))
    res_df = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    if len(res_df):
        res_df = res_df[[id_col] + [c for c in res_df.columns if c != id_col]]
    res_df.attrs['errors'] = errs
    if not enable_entity_summary:
        return res_df
    from .summary import columns
    summ = pd.DataFrame(rows, columns=columns('affogato'))
    return res_df, summ
