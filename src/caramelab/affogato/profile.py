"""Entity-level temporal profile (model-independent part of the entity summary).

This file is identical in crepe and affogato. Every value describes the history *before* ``as_of`` only
(observations at or after ``as_of`` are ignored), so adding later data never changes a summary for an earlier
``as_of``. Values that cannot be computed are NaN, with the support count beside them (never a fake zero); the
column ``profile_notes`` lists why. All metrics are descriptive: they say how a series behaved, not how well a model
will forecast it, and they are not probabilities.

Windows are counted in complete local days ending at the last complete day before ``as_of``. Days follow the shared
input contract (validation.py): wall-clock local days, a day is complete only when every real hour is present.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .validation import HOURS, InputError, as_series, to_days

SCHEMA_VERSION = '1.0'
YEAR = 364


def _nan(*_):
    return np.nan


def _corr(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def _shape_recurrence(S, ok, lag, last, window=90):
    """Mean Pearson correlation between normalised profiles of day d and day d - lag for the last `window` days."""
    d = np.arange(max(lag, last - window + 1), last + 1)
    d = d[ok[d] & ok[d - lag]]
    if len(d) < 10:
        return np.nan, len(d)
    a, b = S[d], S[d - lag]
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    r = np.where(den > 0, (a * b).sum(1) / np.where(den > 0, den, 1), np.nan)
    r = r[np.isfinite(r)]
    return (float(r.mean()) if len(r) >= 10 else np.nan), int(len(r))


def series_profile(y, as_of=None, timestamps=None, additive: bool = True) -> dict:
    """Profile of one hourly series up to (not including) ``as_of`` (default: just after the last observation).

    Returns an ordered dict of scalar columns (see the data dictionary). Raises nothing for valid series; an input that
    breaks the contract gives status 'invalid_input' and the reason, with every metric NaN."""
    out = {'profile_schema_version': SCHEMA_VERSION, 'profile_status': 'ok', 'profile_reason': ''}
    notes = []
    try:
        v = as_series(y, timestamps).sort_index()
        if as_of is not None:
            ts = pd.Timestamp(as_of)
            if v.index.tz is not None and ts.tz is None:
                ts = ts.tz_localize(v.index.tz)
            v = v[v.index < ts]
        if v.empty:
            raise InputError('no observations before as_of')
        days, info = to_days(v)
    except (InputError, ValueError) as e:
        out.update(profile_status='invalid_input', profile_reason=str(e))
        return out
    Y = days[HOURS].to_numpy(float)
    dts = pd.DatetimeIndex(days.date)
    n = len(Y)
    ok = np.isfinite(Y).all(1)
    E = np.where(ok, Y.sum(1) if n else 0, np.nan)
    pos = ok & (E > 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        S = np.where(pos[:, None], Y / np.where(pos, E, 1)[:, None], np.nan)
    last = int(np.flatnonzero(ok)[-1]) if ok.any() else -1
    idx = v.index
    # ---------------------------------------------------------------- quality
    hours_exp = n * 24
    fin = int(np.isfinite(v.to_numpy()).sum())
    runs, longest, cur = 0, 0, 0
    for k in ok:
        if not k:
            cur += 1
            if cur == 1:
                runs += 1
            longest = max(longest, cur)
        else:
            cur = 0
    out.update(
        hist_first=idx.min(), hist_last=idx.max(), hist_last_complete_day=dts[last] if last >= 0 else pd.NaT,
        span_days=n, hours_expected=hours_exp, hours_finite=fin, finite_coverage=fin / hours_exp if hours_exp else np.nan,
        days_complete=int(ok.sum()), complete_day_share=float(ok.mean()) if n else np.nan,
        gap_count=runs, longest_gap_days=longest,
        recent7_complete_days=int(ok[max(0, n - 7):].sum()),
        recent28_complete_share=float(ok[max(0, n - 28):].mean()) if n else np.nan,
        timezone=info['tz'] or 'naive',
        clock_policy=('local wall clock; spring-forward hour = 0, fall-back hour summed' if info['tz']
                      else 'naive timestamps taken as wall clock, 24 hours every day'),
        duplicates_found=False, off_grid_found=False, invalid_values_found=False,
    )
    w = np.arange(max(0, n - 365), n)
    pair = w[w >= YEAR]
    both = pair[ok[pair] & ok[pair - YEAR]]
    out.update(annual_overlap_days=int(len(both)),
               annual_overlap_share=float(len(both) / max(1, len(w))) if n >= YEAR + 1 else np.nan)
    if n < YEAR + 1:
        notes.append('less than a year of history: annual metrics undefined')
    hv = v.to_numpy()[np.isfinite(v.to_numpy())]
    out.update(zero_hour_share=float((hv == 0).mean()) if len(hv) else np.nan,
               zero_day_share=float((E[ok] == 0).mean()) if ok.any() else np.nan)
    e365 = E[w][ok[w]]
    med28 = pd.Series(E).rolling(28, min_periods=14).median().shift(1).to_numpy()
    spike = ok & np.isfinite(med28) & (med28 > 0) & (E > 2.5 * med28)
    out['inferred_spike_days_365'] = int(spike[w].sum())
    out['source_quality_flags'] = 'not provided (no source flags in the input contract)'
    # ---------------------------------------------------------------- magnitude
    def mean_last(k, end=None):
        end = n if end is None else end
        x = E[max(0, end - k):end]
        x = x[np.isfinite(x)]
        return (float(x.mean()) if len(x) >= max(1, int(.7 * k)) else np.nan), int(len(x))

    m7, _ = mean_last(7); m28, s28 = mean_last(28); m56, _ = mean_last(56); p28, _ = mean_last(28, n - 28)
    m365, s365 = mean_last(365)
    q1, med, q3 = (np.percentile(e365, [25, 50, 75]) if len(e365) >= 28 else (np.nan,) * 3)
    mad = np.median(np.abs(e365 - med)) if len(e365) >= 28 else np.nan
    ya, ys = mean_last(28, n - YEAR) if n > YEAR + 28 else (np.nan, 0)
    out.update(
        additive_target=bool(additive),
        level_daily_mean_28=m28, level_daily_mean_365=m365, level_daily_median_365=float(med) if np.isfinite(med) else np.nan,
        level_daily_iqr_365=float(q3 - q1) if np.isfinite(q1) else np.nan,
        level_robust_cv_365=float(1.4826 * mad / med) if np.isfinite(mad) and med > 0 else np.nan,
        level_support_365=s365,
        trend_7v28=m7 / m28 - 1 if m28 and np.isfinite(m28) and m28 > 0 else np.nan,
        trend_28v_prev28=m28 / p28 - 1 if p28 and np.isfinite(p28) and p28 > 0 else np.nan,
        trend_56v365=m56 / m365 - 1 if np.isfinite(m365) and m365 > 0 else np.nan,
        yoy_level_ratio=m28 / ya if np.isfinite(ya) and ya > 0 and np.isfinite(m28) else np.nan,
        yoy_support_days=int(ys),
    )
    if not additive:
        notes.append('non-additive target: daily totals are sums of hourly values, read them as daily means x 24')
    recent = v[v.index >= v.index.max() - pd.Timedelta(days=28)].to_numpy()
    recent = recent[np.isfinite(recent)]
    nz = np.flatnonzero(recent > 0)
    out['adi_hours_28'] = float(np.diff(nz).mean()) if len(nz) >= 2 else np.nan
    # ---------------------------------------------------------------- shape
    d90 = np.arange(max(0, n - 90), n)
    s90 = d90[pos[d90]]
    if len(s90) >= 10:
        mp = S[s90].mean(0)
        out['shape_variability_90'] = float(np.abs(S[s90] - mp).sum(1).mean())
        wkd = s90[dts[s90].day_of_week < 5]; wke = s90[dts[s90].day_of_week >= 5]
        out['shape_weekday_weekend_l1'] = (float(np.abs(S[wkd].mean(0) - S[wke].mean(0)).sum())
                                           if len(wkd) >= 5 and len(wke) >= 3 else np.nan)
    else:
        out['shape_variability_90'] = out['shape_weekday_weekend_l1'] = np.nan
        notes.append('fewer than 10 non-zero complete days in the last 90: shape metrics undefined')
    out['shape_support_90'] = int(len(s90))
    for lag in (1, 7, 28, 364, 365, 366):
        r, sup = _shape_recurrence(S, pos, lag, n - 1)
        out[f'shape_recur_lag{lag}'] = r
        out[f'shape_recur_lag{lag}_support'] = sup
    short = [_shape_recurrence(S, pos, lag, n - 1)[0] for lag in (28, 35, 42, 49, 56)]
    short = [x for x in short if np.isfinite(x)]
    out['shape_recur_short_same_weekday'] = float(np.mean(short)) if short else np.nan
    d56 = np.arange(max(0, n - 56), n)
    d56 = d56[pos[d56]]
    if len(d56) >= 10:
        pk = Y[d56].argmax(1)
        mode = int(np.bincount(pk, minlength=24).argmax())
        out.update(peak_hour_mode_56=mode, peak_concentration_56=float((np.abs(pk - mode) <= 2).mean()),
                   peak_hour_std_56=float(pk.std()),
                   peak_magnitude_cv_56=float(Y[d56].max(1).std() / Y[d56].max(1).mean()))
    else:
        out.update(peak_hour_mode_56=np.nan, peak_concentration_56=np.nan, peak_hour_std_56=np.nan,
                   peak_magnitude_cv_56=np.nan)
    out['peak_support_56'] = int(len(d56))
    # ---------------------------------------------------------------- seasonality
    if len(d56) >= 14:
        Yd = Y[d56]; Ed = E[d56]
        mp = S[d56].mean(0)
        fit = Ed[:, None] * mp
        base = np.repeat((Ed / 24)[:, None], 24, 1)
        sst = ((Yd - base) ** 2).sum()
        out['season_daily_strength_56'] = float(np.clip(1 - ((Yd - fit) ** 2).sum() / sst, 0, 1)) if sst > 0 else np.nan
    else:
        out['season_daily_strength_56'] = np.nan
    es = pd.Series(E[w], index=dts[w])
    if es.notna().sum() >= 56:
        trend = es.rolling(29, center=True, min_periods=14).mean()
        det = (es / trend).dropna()
        det = det[np.isfinite(det)]
        if len(det) >= 56 and det.var() > 0:
            dow_mean = det.groupby(det.index.day_of_week).transform('mean')
            out['season_weekly_strength_365'] = float(np.clip(1 - (det - dow_mean).var() / det.var(), 0, 1))
        else:
            out['season_weekly_strength_365'] = np.nan
    else:
        out['season_weekly_strength_365'] = np.nan
    wk = pd.Series(E, index=dts).resample('W-SUN').agg(['sum', 'count'])
    wk = wk['sum'].where(wk['count'] == 7)
    lw = np.log1p(wk.to_numpy())
    def wcorr(lag, k=52):
        if len(lw) < lag + 12:
            return np.nan, 0
        a = lw[-k:] if len(lw) >= k else lw
        b = lw[-k - lag:len(lw) - lag] if len(lw) >= k + lag else lw[:len(lw) - lag][-len(a):]
        a = a[-len(b):]
        m = np.isfinite(a) & np.isfinite(b)
        return (_corr(a[m], b[m]) if m.sum() >= 12 else np.nan), int(m.sum())
    ra, sa = wcorr(52)
    rs_ = [wcorr(l)[0] for l in (4, 5, 6, 7, 8)]
    rs_ = [x for x in rs_ if np.isfinite(x)]
    out.update(season_annual_mag_r=ra, season_annual_mag_support_weeks=sa,
               season_short_mag_r=float(np.mean(rs_)) if rs_ else np.nan)
    out['season_annual_mag_excess'] = (ra - out['season_short_mag_r'] if np.isfinite(ra) and rs_ else np.nan)
    sr = out['shape_recur_lag364']
    out['season_annual_shape_excess'] = (sr - out['shape_recur_short_same_weekday']
                                         if np.isfinite(sr) and np.isfinite(out['shape_recur_short_same_weekday'])
                                         else np.nan)
    # ---------------------------------------------------------------- descriptive predictability proxies
    def cv_last(k):
        x = E[max(0, n - k):n]; x = x[np.isfinite(x)]
        return float(x.std() / x.mean()) if len(x) >= max(3, int(.7 * k)) and x.mean() > 0 else np.nan
    out['pred_mag_volatility_7'] = cv_last(7)
    out['pred_mag_volatility_28'] = cv_last(28)
    d7 = np.arange(max(1, n - 7), n)
    d7 = d7[pos[d7] & pos[d7 - 1]]
    out['pred_shape_volatility_7'] = float(np.abs(S[d7] - S[d7 - 1]).sum(1).mean()) if len(d7) >= 3 else np.nan
    d28 = np.arange(max(1, n - 28), n)
    d28 = d28[ok[d28] & ok[d28 - 1] & (E[d28 - 1] > 0)]
    out['pred_transition_rate_28'] = (float((np.abs(E[d28] - E[d28 - 1]) / E[d28 - 1] > .5).mean())
                                      if len(d28) >= 14 else np.nan)
    if n >= 120 and pos[n - 7:].sum() >= 5:
        cur = np.nanmean(S[n - 7:][pos[n - 7:]], 0)
        hist = pd.DataFrame(S).rolling(7, min_periods=5).mean().to_numpy()
        cand = np.arange(max(7, n - 365), n - 28)
        cand = cand[np.isfinite(hist[cand]).all(1)]
        if len(cand) >= 20:
            dist = np.abs(hist[cand] - cur).sum(1)
            out['pred_familiarity_nearest'] = float(dist.min() / max(np.median(dist), 1e-12))
        else:
            out['pred_familiarity_nearest'] = np.nan
    else:
        out['pred_familiarity_nearest'] = np.nan
    # ---------------------------------------------------------------- reference skill (causal, completed days)
    k = np.arange(max(7, n - 56), n)
    k = k[ok[k] & ok[k - 7]]
    if len(k) >= 14 and np.isfinite(m365) and m365 > 0:
        a, f = Y[k], Y[k - 7]
        hs = np.nanmax(Y[w]) if ok[w].any() else np.nan
        out.update(ref_week_naive_daily_mae_56=float(np.abs(a.sum(1) - f.sum(1)).mean() / m365),
                   ref_week_naive_nmae_56=float(np.abs(a - f).mean() / hs) if hs > 0 else np.nan,
                   ref_week_naive_peak_hit_56=float((np.abs(a.argmax(1) - f.argmax(1)) <= 2).mean()))
    else:
        out.update(ref_week_naive_daily_mae_56=np.nan, ref_week_naive_nmae_56=np.nan, ref_week_naive_peak_hit_56=np.nan)
    out['ref_week_naive_support'] = int(len(k))
    k = np.arange(max(YEAR, n - 56), n)
    k = k[ok[k] & ok[k - YEAR]] if n > YEAR else np.array([], int)
    out['ref_year_naive_daily_mae_56'] = (float(np.abs(E[k] - E[k - YEAR]).mean() / m365)
                                          if len(k) >= 14 and np.isfinite(m365) and m365 > 0 else np.nan)
    out['ref_year_naive_support'] = int(len(k))
    out['error_risk_probability'] = np.nan
    out['error_risk_method'] = 'not estimated: no calibrated risk model (descriptive proxies only)'
    out['profile_notes'] = '; '.join(notes)
    return out
