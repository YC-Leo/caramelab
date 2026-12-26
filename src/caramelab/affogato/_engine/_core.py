"""Per-entity array routines shared by every estimator.

This is the numerical engine; the public API in affogato.model wraps it unchanged.
Everything works on one entity at a time, on a calendar-complete daily index (missing days are NaN rows, never imputed).
For a target day i forecast at lead L, the issue day is j = i - L: only days <= j are used.
"""
import numpy as np
import pandas as pd

HOURS = [f'h{k}' for k in range(24)]
WINDOWS = (3, 7, 14, 28, 56)


def build_entity(dates, Y, eval_start=None, pad_days=0, holidays=None, scale=None, dscale=None):
    """One entity's arrays. dates: day stamps; Y: (n, 24) hourly values. pad_days appends empty future days (for live
    prediction). Scales use valid days before eval_start (all valid days if None) and need at least 90 of them;
    scale / dscale override them (used to keep the fit-time scales when predicting from newer data)."""
    d = pd.DataFrame(np.asarray(Y, float), index=pd.DatetimeIndex(dates)).sort_index().asfreq('D')
    if pad_days:
        d = d.reindex(pd.date_range(d.index[0], d.index[-1] + pd.Timedelta(days=pad_days), freq='D'))
    dt, n = d.index, len(d)
    y = d.values.astype(float)
    e = y.sum(1)
    valid = np.isfinite(e) & (e > 0)
    pre = valid if eval_start is None else valid & (dt < pd.Timestamp(eval_start))
    if scale is None:
        scale = y[pre].max() if pre.sum() >= 90 else np.nan
    dow, doy = dt.day_of_week.values, dt.day_of_year
    cal = np.c_[np.eye(7)[dow], np.sin(doy * 2 * np.pi / 365.25), np.cos(doy * 2 * np.pi / 365.25)]
    with np.errstate(invalid='ignore', divide='ignore'):
        rawshape = y / e[:, None]
    D = y.reshape(n, 4, 6).sum(2)
    hday = np.array([x in holidays for x in dt.date], float) if holidays is not None else np.zeros(n)
    if dscale is None:
        dscale = np.nanmean(D[pre]) if pre.any() else np.nan
    return dict(dt=dt, n=n, y=y, e=e, valid=valid, scale=scale, dow=dow, cal=cal, rawshape=rawshape, D=D,
                dscale=dscale, hday=hday)


def history_candidates(M, L, targets):
    """8 direct history forecasts (last, weekly, mean3..56, EWMA hl 7) and 15 history features for each target day.
    Eligibility: the issue day, the same-weekday day and enough of each window must be valid."""
    y, e, valid, scale, n = M['y'], M['e'], M['valid'], M['scale'], M['n']
    P = np.full((n, 8, 24), np.nan)
    H = np.full((n, 15), np.nan)
    for i in np.flatnonzero(targets | valid):
        j = i - L
        k = i - 7 * ((L + 6) // 7)                       # same weekday, at least L days back
        if j < 55 or not valid[j] or not valid[k]:
            continue
        a = np.arange(j - 55, j + 1)
        a = a[valid[a]]
        b = [a[a >= j - w + 1] for w in WINDOWS]
        if any(len(x) < max(1, int(w * .7)) for x, w in zip(b, WINDOWS)):
            continue
        P[i] = [y[j], y[k], *[y[x].mean(0) for x in b], np.average(y[a], axis=0, weights=2. ** (-(j - a) / 7))]
        H[i] = np.r_[np.log1p([e[j], *[e[x].mean() for x in b], e[b[1]].std()]),
                     y[j].reshape(6, 4).sum(1) / scale,
                     (e[j] - e[b[1]].mean()) / scale,
                     (e[b[1]].mean() - e[b[3]].mean()) / scale]
    have = np.isfinite(P).all((1, 2))
    return P, H, have


def eligible(M, L, have, targets, min_past=28, lookback=56):
    """Eligibility rule: a target needs >= min_past valid days with candidates among the lookback days
    ending at its issue day. Returns (ok_valid: usable past/training days, ok_target: forecastable targets)."""
    n = M['n']
    okv = have & M['valid']
    ok = np.zeros(n, bool)
    for i in np.flatnonzero(have & (targets | M['valid'])):
        j = i - L
        a = np.arange(max(0, j - lookback + 1), j + 1)
        ok[i] = okv[a].sum() >= min_past
    return ok & M['valid'], ok & targets


def analogue_shapes(M, L, ok, ewma_weight=.5, n_analogues=20, halflife=7, library_days=365, recent_days=56):
    """Hourly shape = ewma_weight x EW-normalised recent profile + (1 - ewma_weight) x weighted mean of the n most
    similar past days (analogues). Also returns V, the issue-time volatility of the last 7 days (day tier signal)."""
    y, e, valid, scale, n, dow, rs = M['y'], M['e'], M['valid'], M['scale'], M['n'], M['dow'], M['rawshape']
    Z = np.full((n, 24), np.nan)
    V = np.full(n, np.nan)
    for i in np.flatnonzero(ok):
        j = i - L
        a = np.arange(max(0, j - library_days + 1), j + 1)
        a = a[valid[a]]
        b = a[a >= j - recent_days + 1]
        norm = np.average(rs[b], axis=0, weights=2. ** (-(j - b) / halflife))
        if ewma_weight < 1:
            c = a - L
            cok = (c >= 0) & valid[np.maximum(c, 0)]
            a1, c = a[cok], c[cok]
            dist = ((rs[c] - rs[j]) ** 2).sum(1) * 24 + np.log(e[c] / e[j]) ** 2 * .1 + .15 * (dow[a1] != dow[i])
            ix = np.argsort(dist)[:n_analogues]
            aw = 1 / (.02 + dist[ix])
            analog = np.average(rs[a1[ix]], axis=0, weights=aw)
            Z[i] = ewma_weight * norm + (1 - ewma_weight) * analog
        else:
            Z[i] = norm
        V[i] = np.sqrt(np.var(y[b[b >= j - 6]], axis=0).mean()) / scale
    return Z, V


def serving_cut(dt, L, cuts, strict_quarter=True):
    """Index of the refit cut that serves each target day (-1 = none). A model refit at cut c (trained on days < c)
    serves targets whose issue day j = i - L is >= c - 1. strict_quarter=True: a cut serves
    only targets before the next cut (so the first L - 1 days of each period get no forecast)."""
    idx = np.full(len(dt), -1)
    for k, c in enumerate(cuts):
        nxt = cuts[k + 1] if k + 1 < len(cuts) else None
        m = dt >= c + pd.Timedelta(days=L - 1)
        if strict_quarter and nxt is not None:
            m &= dt < nxt
        idx[m] = k
    return idx


def ew_residual_mean(y, base, have, i, L, halflife, window, min_obs):
    j = i - L
    a = np.arange(max(0, j - window + 1), j + 1)
    a = a[have[a]]
    if len(a) >= min_obs:
        return np.average(y[a] - base[a], axis=0, weights=2. ** (-(j - a) / halflife))
    return 0.
